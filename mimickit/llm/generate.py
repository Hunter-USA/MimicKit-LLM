"""
Writes a task module with Claude and retries until it passes the execution check.

    import llm.generate as generate
    client = generate.make_client()
    record = generate.generate_until_pass(client, "claude-sonnet-5-5", task_text, bank_file, out_dir)

The client uses the standard Anthropic credentials: ANTHROPIC_API_KEY if set, otherwise the
`ant auth login` profile. Nothing here reads, prints or saves a credential.
"""

import hashlib
import json
import os
import re
import sys
import time

MIMICKIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if (MIMICKIT_DIR not in sys.path):
    sys.path.insert(0, MIMICKIT_DIR)

import llm.exec_check as exec_check

TEMPLATE_FILE = os.path.join(MIMICKIT_DIR, "llm", "templates", "task_template.py")

DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_EFFORT = "high"
MAX_TOKENS = 32000
CLIENT_MAX_RETRIES = 4
HASH_LEN = 12

# USD per million tokens, Claude API, prompts under 100K tokens
PRICES = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00},
}
CACHE_WRITE_MULT = 1.25
CACHE_READ_MULT = 0.1

STATUS_PASSED = "passed"
STATUS_FAILED = "failed"
STATUS_REFUSED = "refused"
STATUS_API_ERROR = "api_error"

SYSTEM_PROMPT = """\
You write task modules for MimicKit, where a physically simulated humanoid with a sword and \
shield is trained with reinforcement learning. A pretrained low-level controller turns latent \
commands into natural motion, and a high-level controller (HLC) is trained on your reward to \
choose those commands.

The user gives you the module template, which documents the state, the allowed helpers and the \
rules, and then a task. Write a new module for that task in the template's format: the same \
constants and the two functions compute_reward and check_success.

Reply with the complete module in one ```python code block. Every module is checked \
automatically on saved states before training. If the check fails, you get its message; reply \
with the complete corrected module, again in one ```python code block."""

FIX_REQUEST = "Fix the module and reply with the complete corrected module in one ```python code block."
NO_CODE_MESSAGE = ("Your reply had no ```python code block with compute_reward and check_success. "
                   "Reply with the complete module in one ```python code block.")
TRUNCATED_MESSAGE = ("Your reply was cut off before the module was complete. Reply with only the "
                     "complete module in one ```python code block.")

CODE_BLOCK_RE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


def make_client():
    import anthropic
    return anthropic.Anthropic(max_retries=CLIENT_MAX_RETRIES)

def read_template():
    with open(TEMPLATE_FILE, "r", encoding="utf-8") as f:
        return f.read()

def build_first_message(task_text, template_text=None):
    template_text = read_template() if (template_text is None) else template_text
    return ("Template (mimickit/llm/templates/task_template.py):\n\n"
            "```python\n{}\n```\n\n{}".format(template_text.rstrip(), task_text.strip()))

def extract_code(text):
    """
    The last fenced block that defines both functions, else the last fenced block, else None.
    """
    blocks = CODE_BLOCK_RE.findall(text or "")
    if (len(blocks) == 0):
        return None

    full = [b for b in blocks if ("def compute_reward" in b and "def check_success" in b)]
    code = full[-1] if (len(full) > 0) else blocks[-1]
    return code.strip() + "\n"

def calc_cost(model, usage):
    price = PRICES.get(model)
    if (price is None):
        return None
    cost = (usage["input_tokens"] * price["input"]
            + usage["cache_creation_input_tokens"] * price["input"] * CACHE_WRITE_MULT
            + usage["cache_read_input_tokens"] * price["input"] * CACHE_READ_MULT
            + usage["output_tokens"] * price["output"]) / 1e6
    return cost

def generate_until_pass(client, model, task_text, bank_file, out_dir,
                        max_attempts=DEFAULT_MAX_ATTEMPTS, effort=DEFAULT_EFFORT, check_timeout=None):
    """
    Returns a record of the sample: status, attempts, the passing code file, cost and per-attempt
    details. Writes attempt_K.py, attempt_K_check.json and transcript.json to out_dir.
    Authentication, permission and bad-request errors are raised, since they affect every sample.
    """
    import anthropic

    os.makedirs(out_dir, exist_ok=True)
    check_timeout = exec_check.DEFAULT_TIMEOUT if (check_timeout is None) else check_timeout

    messages = [{"role": "user", "content": build_first_message(task_text)}]
    attempts = []
    status = STATUS_FAILED
    final_code_file = None
    final_hash = None
    error = None
    start_time = time.time()

    for k in range(1, max_attempts + 1):
        api_start = time.time()
        try:
            with client.messages.stream(model=model, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT,
                                        messages=messages, thinking={"type": "adaptive"},
                                        output_config={"effort": effort}) as stream:
                response = stream.get_final_message()
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
            status = STATUS_API_ERROR
            error = "{}: {}".format(type(e).__name__, str(e)[:300])
            break
        except anthropic.APIStatusError as e:
            if (e.status_code >= 500):
                status = STATUS_API_ERROR
                error = "{}: {}".format(type(e).__name__, str(e)[:300])
                break
            raise
        api_seconds = time.time() - api_start

        usage = _usage_dict(response.usage)
        text = "".join(b.text for b in response.content if (b.type == "text"))
        attempt = {"attempt": k, "stop_reason": response.stop_reason, "usage": usage,
                   "cost": calc_cost(model, usage), "api_seconds": round(api_seconds, 2),
                   "check_seconds": 0.0, "ok": False, "check": None, "message": None,
                   "code_file": None, "code_hash": None}
        # the blocks go back unchanged, thinking blocks included
        messages.append({"role": "assistant", "content": response.content})

        if (response.stop_reason == "refusal"):
            attempt["check"] = "refusal"
            attempts.append(attempt)
            status = STATUS_REFUSED
            break

        code = extract_code(text)
        if (code is None):
            feedback = TRUNCATED_MESSAGE if (response.stop_reason == "max_tokens") else NO_CODE_MESSAGE
            attempt["check"] = "truncated" if (response.stop_reason == "max_tokens") else "format"
            attempt["message"] = feedback
            attempts.append(attempt)
            messages.append({"role": "user", "content": feedback})
            continue

        code_file = os.path.join(out_dir, "attempt_{}.py".format(k))
        with open(code_file, "w", encoding="utf-8", newline="\n") as f:
            f.write(code)
        with open(code_file, "rb") as f:
            code_hash = hashlib.sha256(f.read()).hexdigest()[:HASH_LEN]

        result = exec_check.run_exec_check(code_file, bank_file, timeout=check_timeout)
        with open(os.path.join(out_dir, "attempt_{}_check.json".format(k)), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        attempt.update({"code_file": code_file, "code_hash": code_hash, "ok": result["ok"],
                        "check": result["check"], "message": result["message"],
                        "check_seconds": result["seconds"]})
        attempts.append(attempt)

        if (result["ok"]):
            status = STATUS_PASSED
            final_code_file = code_file
            final_hash = code_hash
            break

        messages.append({"role": "user", "content": result["message"] + "\n\n" + FIX_REQUEST})

    with open(os.path.join(out_dir, "transcript.json"), "w", encoding="utf-8") as f:
        json.dump({"model": model, "effort": effort, "system": SYSTEM_PROMPT,
                   "messages": [_message_dict(m) for m in messages]}, f, indent=2)

    costs = [a["cost"] for a in attempts if (a["cost"] is not None)]
    record = {
        "model": model,
        "status": status,
        "attempts": len(attempts),
        "first_pass": (len(attempts) > 0 and attempts[0]["ok"]),
        "final_code_file": final_code_file,
        "final_hash": final_hash,
        "cost": sum(costs) if (len(costs) > 0) else None,
        "usage": {key: sum(a["usage"][key] for a in attempts) for key in _USAGE_KEYS},
        "seconds": round(time.time() - start_time, 2),
        "error": error,
        "attempt_records": attempts,
    }
    return record

_USAGE_KEYS = ["input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"]

def _usage_dict(usage):
    return {key: int(getattr(usage, key, 0) or 0) for key in _USAGE_KEYS}

def _message_dict(message):
    content = message["content"]
    if (not isinstance(content, str)):
        content = [(b.to_dict() if hasattr(b, "to_dict") else b) for b in content]
    return {"role": message["role"], "content": content}
