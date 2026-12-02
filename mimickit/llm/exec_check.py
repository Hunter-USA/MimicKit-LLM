"""
Execution check for an LLM-generated task module: runs it on a saved state bank, without a
simulator, and reports a JSON result.

    python mimickit/llm/exec_check.py --code_file cand.py --bank_file data/task_code/state_banks/location.pt

"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

MIMICKIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if (MIMICKIT_DIR not in sys.path):
    sys.path.insert(0, MIMICKIT_DIR)

DEFAULT_TIMEOUT = 60.0 # s

MAX_CODE_FRAMES = 5
MAX_STDERR_LINES = 5
MAX_ERROR_CHARS = 400
MAX_MESSAGE_CHARS = 1500

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_SETUP = 2

SETUP_CHECK = "setup"

CHECK_DESCRIPTIONS = {
    "setup": "setting up the check (not caused by the code)",
    "load": "loading the module and finding compute_reward and check_success",
    "structure": "the first call of compute_reward and the structure of its output",
    "reward": "compute_reward on the test states",
    "success": "check_success on the test states",
    "term_varies": "every reward term must vary across states",
    "total_varies": "the total reward must vary across states",
    "success_not_always": "check_success must not be true in every state",
    "batch_size": "the same results for batches of 1 and 7 states as in the full batch",
    "timeout": "finishing within the time limit",
    "crash": "the process running the code exited without a result",
}

GROUP_DESCRIPTIONS = {
    "sim": "ordinary states from the simulator",
    "target_at_root": "the target is exactly at the character's root",
    "on_command": "the velocity exactly matches the commanded velocity",
    "zero_velocity": "the character is not moving (zero velocity, root_pos == prev_root_pos)",
    "facing_opposite": "the character faces exactly opposite the command",
    "lying": "the character is lying on the ground",
}


#####################################################################
###============================parent=============================###
#####################################################################

def run_exec_check(code_file, bank_file, timeout=DEFAULT_TIMEOUT, device=None):
    """
    Runs the check in a worker process and returns the result dict.
    result["ok"] is True if every check passed.
    """
    start_time = time.time()
    code_file = os.path.abspath(code_file)
    bank_file = os.path.abspath(bank_file)
    scrub = _make_scrubber([code_file, bank_file])

    result = None
    for path, name in [(code_file, "code file"), (bank_file, "state bank")]:
        if (not os.path.isfile(path)):
            result = _fail_result(SETUP_CHECK, "FileNotFoundError", "{} not found: {}".format(name, path), scrub=scrub)

    if (result is None):
        result = _run_worker(code_file, bank_file, timeout, device, scrub)

    result["code_file"] = code_file
    result["bank_file"] = bank_file
    result["seconds"] = round(time.time() - start_time, 2)
    return result

def _run_worker(code_file, bank_file, timeout, device, scrub):
    fd, out_json = tempfile.mkstemp(prefix="exec_check_", suffix=".json")
    os.close(fd)

    cmd = [sys.executable, os.path.abspath(__file__), "--worker",
           "--code_file", code_file, "--bank_file", bank_file, "--out_json", out_json]
    if (device is not None):
        cmd += ["--device", device]

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout, env=env,
                                  text=True, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            msg = ("The code did not finish within {:g} s, for example because of an infinite loop "
                   "or a slow Python loop over the batch.").format(timeout)
            return _fail_result("timeout", "TimeoutError", msg, scrub=scrub)

        result = None
        if (os.path.getsize(out_json) > 0):
            with open(out_json, "r", encoding="utf-8") as f:
                result = json.load(f)

        if (result is None):
            stderr_lines = [l for l in (proc.stderr or "").splitlines() if l.strip() != ""]
            tail = [scrub(l) for l in stderr_lines[-MAX_STDERR_LINES:]]
            msg = "The process exited with code {} without a result (a crash, or the code ended the process).".format(proc.returncode)
            result = _fail_result("crash", "ProcessExit", msg, traceback_lines=tail,
                                  traceback_title="Last lines of the process's error output:", scrub=scrub)
    finally:
        try:
            os.remove(out_json)
        except OSError:
            pass

    return result

#####################################################################
###============================worker=============================###
#####################################################################

def run_worker(code_file, bank_file, device, out_json):
    raise NotImplementedError


#####################################################################
###============================results============================###
#####################################################################

def _fail_result(check, error_type, error_msg, traceback_lines=None, failing_groups=None,
                 traceback_title="Traceback (generated code only, most recent call last):", scrub=None):
    scrub = scrub if (scrub is not None) else (lambda s: s)
    error_msg = scrub(error_msg)
    if (len(error_msg) > MAX_ERROR_CHARS):
        error_msg = error_msg[:MAX_ERROR_CHARS] + " ..."
    traceback_lines = traceback_lines or []

    lines = ["Execution check failed at '{}': {}.".format(check, CHECK_DESCRIPTIONS.get(check, check))]
    lines.append("{}: {}".format(error_type, error_msg) if (error_type is not None) else error_msg)

    if (failing_groups):
        descs = ["{} ({})".format(GROUP_DESCRIPTIONS.get(g, g), g) for g in failing_groups]
        lines.append("It fails only on these test states: " + "; ".join(descs) + ".")

    if (len(traceback_lines) > 0):
        lines.append(traceback_title)
        lines += traceback_lines

    message = "\n".join(lines)
    if (len(message) > MAX_MESSAGE_CHARS):
        message = message[:MAX_MESSAGE_CHARS] + "\n..."

    return {"ok": False, "check": check, "error_type": error_type, "message": message,
            "traceback": traceback_lines, "failing_groups": failing_groups}

def _make_scrubber(paths):
    # no local paths in anything sent to the LLM
    replacements = []
    for path in paths:
        path = os.path.abspath(path)
        base = os.path.basename(path)
        for variant in {path, path.replace("\\", "/"), os.path.normcase(path)}:
            replacements.append((variant, base))
    replacements.append((MIMICKIT_DIR + os.sep, ""))
    replacements.sort(key=lambda r: -len(r[0]))
    abs_path_re = re.compile(r"(?:[A-Za-z]:[\\/]|/(?:home|Users|tmp|usr)/)[^\s'\"<>|]*[\\/]([^\s'\"<>|\\/]+)")

    def scrub(text):
        if (not isinstance(text, str)):
            return text
        for old, new in replacements:
            text = text.replace(old, new)
        return abs_path_re.sub(r"\1", text)
    return scrub


#####################################################################
###==============================cli==============================###
#####################################################################

def main(argv):
    parser = argparse.ArgumentParser(description="Run an LLM-generated task module on a state bank.")
    parser.add_argument("--code_file", required=True)
    parser.add_argument("--bank_file", required=True)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--device", default=None, help="default: cuda:0 if available, else cpu")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--out_json", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv[1:])

    if (args.worker):
        run_worker(args.code_file, args.bank_file, args.device, args.out_json)
        return EXIT_PASS

    result = run_exec_check(args.code_file, args.bank_file, timeout=args.timeout, device=args.device)
    print(json.dumps(result, indent=2))

    if (result["ok"]):
        return EXIT_PASS
    return EXIT_SETUP if (result["check"] == SETUP_CHECK) else EXIT_FAIL

if __name__ == "__main__":
    sys.exit(main(sys.argv))
