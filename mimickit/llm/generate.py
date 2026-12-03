"""
Writes a task module with an LLM (Claude or GPT) and retries until it passes the execution check.

    import llm.generate as generate
    client = generate.make_client("claude-sonnet-5-5")
    record = generate.generate_until_pass(client, "claude-sonnet-5-5", task_text, bank_file, out_dir)

For the LLM loop, generate_success_until_pass writes a check_success alone (step 0), and
generate_until_pass(..., success_file=...) writes a compute_reward for that fixed check.

The API calls are in providers.py, which uses each SDK's standard credentials: for Anthropic,
ANTHROPIC_API_KEY if set, otherwise the `ant auth login` profile; for OpenAI, OPENAI_API_KEY.
Nothing here reads, prints or saves a credential.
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
import llm.providers as providers

TEMPLATE_FILE = os.path.join(MIMICKIT_DIR, "llm", "templates", "task_template.py")

DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_EFFORT = "high"
MAX_TOKENS = 32000
HASH_LEN = 12

PRICES = providers.PRICES
calc_cost = providers.calc_cost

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

FIXED_SUCCESS_SYSTEM_PROMPT = """\
You write task modules for MimicKit, where a physically simulated humanoid with a sword and \
shield is trained with reinforcement learning. A pretrained low-level controller turns latent \
commands into natural motion, and a high-level controller (HLC) is trained on your reward to \
choose those commands.

The user gives you the module template, which documents the state, the allowed helpers and the \
rules, then a fixed success check, and then a task. The success check is already written and is \
used as it is, so write a new module for that task in the template's format with the same \
constants and only the function compute_reward. Aim the reward at the success that the fixed \
check measures.

Reply with the complete module in one ```python code block. Every module is checked \
automatically on saved states before training. If the check fails, you get its message; reply \
with the complete corrected module, again in one ```python code block."""

SUCCESS_SYSTEM_PROMPT = """\
You write task modules for MimicKit, where a physically simulated humanoid with a sword and \
shield is trained with reinforcement learning. A pretrained low-level controller turns latent \
commands into natural motion, and a high-level controller (HLC) is trained on your reward to \
choose those commands.

The user gives you the module template, which documents the state, the allowed helpers and the \
rules, and then a task. Write only the success check for that task: a module with the template's \
imports, the SUCCESS_FN constant and the function check_success, and no compute_reward. The check \
stays fixed for the whole training loop and judges every reward written for the task, so it must \
be true exactly when the task is accomplished in that state.

Reply with the complete module in one ```python code block. Every module is checked \
automatically on saved states. If the check fails, you get its message; reply with the complete \
corrected module, again in one ```python code block."""

SUCCESS_REQUEST = "Write only check_success for this task."
NO_REWARD_CODE_MESSAGE = ("Your reply had no ```python code block with compute_reward. "
                          "Reply with the complete module in one ```python code block.")
NO_SUCCESS_CODE_MESSAGE = ("Your reply had no ```python code block with check_success. "
                           "Reply with the complete module in one ```python code block.")

REQUIRE_BOTH = ("def compute_reward", "def check_success")
REQUIRE_REWARD = ("def compute_reward",)
REQUIRE_SUCCESS = ("def check_success",)

CODE_BLOCK_RE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


def make_client(model):
    return providers.make_client(providers.provider_of(model))

def read_template():
    with open(TEMPLATE_FILE, "r", encoding="utf-8") as f:
        return f.read()

def build_first_message(task_text, template_text=None, success_code=None):
    # template, then (with a fixed success check) its source, then the task
    template_text = read_template() if (template_text is None) else template_text
    msg = "Template (mimickit/llm/templates/task_template.py):\n\n```python\n{}\n```\n\n".format(template_text.rstrip())
    if (success_code is not None):
        msg += ("Fixed success check (used in place of any check_success you write):\n\n"
                "```python\n{}\n```\n\n".format(success_code.rstrip()))
    return msg + task_text.strip()

def build_success_message(task_text, template_text=None):
    return build_first_message(task_text, template_text) + "\n\n" + SUCCESS_REQUEST

def extract_code(text, required=REQUIRE_BOTH):
    """
    The last fenced block that contains every string in required, else the last fenced block,
    else None.
    """
    blocks = CODE_BLOCK_RE.findall(text or "")
    if (len(blocks) == 0):
        return None

    full = [b for b in blocks if all(r in b for r in required)]
    code = full[-1] if (len(full) > 0) else blocks[-1]
    return code.strip() + "\n"

def generate_until_pass(client, model, task_text, bank_file, out_dir,
                        max_attempts=DEFAULT_MAX_ATTEMPTS, effort=DEFAULT_EFFORT, check_timeout=None,
                        success_file=None):
    """
    Returns a record of the sample: status, attempts, the passing code file, cost and per-attempt
    details. Writes attempt_K.py, attempt_K_check.json and transcript.json to out_dir.
    Authentication, permission and bad-request errors are raised, since they affect every sample.

    With success_file (a fixed check_success that passed run_success_check), the prompt shows that
    check and asks for compute_reward only, and each attempt is checked paired with it.
    """
    check_timeout = exec_check.DEFAULT_TIMEOUT if (check_timeout is None) else check_timeout
    if (success_file is None):
        return _generate(client, model, SYSTEM_PROMPT, build_first_message(task_text), REQUIRE_BOTH,
                         NO_CODE_MESSAGE, lambda f: exec_check.run_exec_check(f, bank_file, timeout=check_timeout),
                         out_dir, max_attempts, effort)

    with open(success_file, "r", encoding="utf-8") as f:
        success_code = f.read()
    run_check = lambda f: exec_check.run_exec_check(f, bank_file, timeout=check_timeout, success_file=success_file)
    extra = {"success_file": os.path.abspath(success_file), "success_hash": _file_hash(success_file)}
    return _generate(client, model, FIXED_SUCCESS_SYSTEM_PROMPT, build_first_message(task_text, success_code=success_code),
                     REQUIRE_REWARD, NO_REWARD_CODE_MESSAGE, run_check, out_dir, max_attempts, effort, extra)

def generate_success_until_pass(client, model, task_text, bank_file, out_dir,
                                max_attempts=DEFAULT_MAX_ATTEMPTS, effort=DEFAULT_EFFORT, check_timeout=None):
    """
    Step 0 of the LLM loop: writes a module with check_success alone and retries until it passes
    exec_check's success-only check. Same record and files as generate_until_pass, plus
    "kind": "success".
    """
    check_timeout = exec_check.DEFAULT_TIMEOUT if (check_timeout is None) else check_timeout
    run_check = lambda f: exec_check.run_success_check(f, bank_file, timeout=check_timeout)
    return _generate(client, model, SUCCESS_SYSTEM_PROMPT, build_success_message(task_text), REQUIRE_SUCCESS,
                     NO_SUCCESS_CODE_MESSAGE, run_check, out_dir, max_attempts, effort, {"kind": "success"})

def _file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:HASH_LEN]

def _generate(client, model, system_prompt, first_message, required, no_code_message, run_check,
              out_dir, max_attempts, effort, extra=None):
    # the retry loop shared by every kind of generation; extra is added to the record and transcript
    os.makedirs(out_dir, exist_ok=True)
    extra = extra or {}

    chat = providers.start_chat(client, model, system_prompt, effort, MAX_TOKENS)
    user_text = first_message
    attempts = []
    status = STATUS_FAILED
    final_code_file = None
    final_hash = None
    error = None
    start_time = time.time()

    for k in range(1, max_attempts + 1):
        api_start = time.time()
        try:
            reply = chat.send(user_text)
        except providers.TransientAPIError as e:
            status = STATUS_API_ERROR
            error = str(e)
            break
        api_seconds = time.time() - api_start

        usage = reply.usage
        attempt = {"attempt": k, "stop_reason": reply.stop_reason, "usage": usage,
                   "cost": calc_cost(model, usage), "api_seconds": round(api_seconds, 2),
                   "check_seconds": 0.0, "ok": False, "check": None, "message": None,
                   "code_file": None, "code_hash": None}

        if (reply.stop == providers.STOP_REFUSAL):
            attempt["check"] = "refusal"
            attempts.append(attempt)
            status = STATUS_REFUSED
            break

        code = extract_code(reply.text, required)
        if (code is None):
            truncated = (reply.stop == providers.STOP_TRUNCATED)
            feedback = TRUNCATED_MESSAGE if truncated else no_code_message
            attempt["check"] = "truncated" if truncated else "format"
            attempt["message"] = feedback
            attempts.append(attempt)
            user_text = feedback
            continue

        code_file = os.path.join(out_dir, "attempt_{}.py".format(k))
        with open(code_file, "w", encoding="utf-8", newline="\n") as f:
            f.write(code)
        with open(code_file, "rb") as f:
            code_hash = hashlib.sha256(f.read()).hexdigest()[:HASH_LEN]

        result = run_check(code_file)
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

        user_text = result["message"] + "\n\n" + FIX_REQUEST

    with open(os.path.join(out_dir, "transcript.json"), "w", encoding="utf-8") as f:
        json.dump(dict({"model": model, "provider": chat.provider, "effort": effort, "system": system_prompt},
                       **extra, messages=chat.transcript()), f, indent=2)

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
    record.update(extra)
    return record

_USAGE_KEYS = providers.USAGE_KEYS
