"""
Execution check for an LLM-generated task module: runs it on a saved state bank, without a
simulator, and reports a JSON result.


    python mimickit/llm/exec_check.py --code_file cand.py --bank_file data/task_code/state_banks/location.pt


The generated code runs in a separate worker process with a timeout, so a hang or crash in it
can't take down the caller. result["message"] is the short text meant for the LLM. It contains no
absolute paths, since it is sent to an external API.

"""


import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback


MIMICKIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if (MIMICKIT_DIR not in sys.path):
    sys.path.insert(0, MIMICKIT_DIR)


DEFAULT_TIMEOUT = 60.0 # s


MIN_RANGE = 1e-4      # a term or total whose max - min is below this is constant
BATCH_TOL = 1e-5      # allowed difference between small-batch and full-batch values
BATCH_SIZES = [1, 7]


MAX_CODE_FRAMES = 5
MAX_STDERR_LINES = 5
MAX_ERROR_CHARS = 400
MAX_MESSAGE_CHARS = 1500
HASH_LEN = 12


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


class CheckFailed(Exception):
    def __init__(self, check, msg, failing_groups=None):
        super().__init__(msg)
        self.check = check
        self.failing_groups = failing_groups
        return


def run_worker(code_file, bank_file, device, out_json):
    stats = dict()
    meta = dict()
    scrub = _make_scrubber([code_file, bank_file])


    try:
        result = _run_checks(code_file, bank_file, device, stats, meta, scrub)
    except CheckFailed as e:
        result = _fail_result(e.check, None, str(e), failing_groups=e.failing_groups, scrub=scrub)
    except BaseException as e:
        # failures inside the module, or GeneratedTask's own validation errors
        check = meta.get("check", SETUP_CHECK)
        failing_groups = meta.get("failing_groups")
        result = _fail_result(check, type(e).__name__, _exc_text(e),
                              traceback_lines=_code_traceback(e, code_file, scrub),
                              failing_groups=failing_groups, scrub=scrub)


    result["stats"] = stats
    for key in ["device", "code_hash", "num_states"]:
        if (key in meta):
            result[key] = meta[key]


    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return


def _run_checks(code_file, bank_file, device, stats, meta, scrub):
    meta["check"] = SETUP_CHECK


    import torch
    import util.generated_task as generated_task
    import util.task_state as task_state


    if (device is None):
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    meta["device"] = device


    bank = torch.load(bank_file, map_location="cpu")
    raw = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in bank["raw"].items()}
    num_states = raw["root_pos"].shape[0]
    groups = bank.get("groups", {"all": [0, num_states]})
    meta["num_states"] = num_states


    def build_state(ids=None):
        if (ids is None):
            return task_state.assemble_task_state(raw)
        ids = torch.as_tensor(ids, device=device, dtype=torch.long)
        sub = {k: (v[ids] if torch.is_tensor(v) else v) for k, v in raw.items()}
        return task_state.assemble_task_state(sub)


    build_state()


    with open(code_file, "rb") as f:
        meta["code_hash"] = hashlib.sha256(f.read()).hexdigest()[:HASH_LEN]


    meta["check"] = "load"
    gen = generated_task.GeneratedTask(code_file)


    meta["check"] = "structure"
    gen.init_terms(build_state())


    meta["check"] = "reward"
    try:
        total, terms = gen.compute_reward(build_state())
    except BaseException:
        meta["failing_groups"] = _find_failing_groups(lambda ids: gen.compute_reward(build_state(ids)), groups)
        raise


    total_cpu = total.detach().float().cpu()
    terms_cpu = {k: v.detach().float().cpu() for k, v in terms.items()}
    stats["total"] = _summarize(total_cpu)
    stats["terms"] = {k: _summarize(v) for k, v in terms_cpu.items()}


    meta["check"] = "success"
    try:
        success = gen.check_success(build_state())
    except BaseException:
        meta["failing_groups"] = _find_failing_groups(lambda ids: gen.check_success(build_state(ids)), groups)
        raise


    success_cpu = success.detach().cpu()
    stats["success_frac"] = round(success_cpu.float().mean().item(), 4)
    stats["success_frac_by_group"] = {name: round(success_cpu[start:end].float().mean().item(), 4)
                                      for name, (start, end) in groups.items()}


    meta["check"] = "term_varies"
    flat = [name for name, val in terms_cpu.items() if _value_range(val) <= MIN_RANGE]
    if (len(flat) > 0):
        desc = ", ".join(["'{}' (always {:.4g})".format(name, terms_cpu[name].mean().item()) for name in flat])
        raise CheckFailed("term_varies", "Reward term {} is constant over all {} test states. A constant term "
                          "teaches nothing; make it depend on the state.".format(desc, num_states))


    meta["check"] = "total_varies"
    if (_value_range(total_cpu) <= MIN_RANGE):
        raise CheckFailed("total_varies", "The total reward is constant over all {} test states (always {:.4g}), "
                          "so it gives the policy nothing to learn from.".format(num_states, total_cpu.mean().item()))


    meta["check"] = "success_not_always"
    if (bool(success_cpu.all())):
        raise CheckFailed("success_not_always", "check_success is true in all {} test states, including ones "
                          "where the task is clearly not done.".format(num_states))


    meta["check"] = "batch_size"
    for batch_ids in _batch_rows(groups, num_states):
        _check_batch(gen, build_state, batch_ids, total_cpu, terms_cpu, success_cpu)


    return {"ok": True, "check": None, "error_type": None, "message": None,
            "traceback": [], "failing_groups": None}


def _check_batch(gen, build_state, ids, total_cpu, terms_cpu, success_cpu):
    n = "{} state{}".format(len(ids), "" if (len(ids) == 1) else "s")
    total, terms = gen.compute_reward(build_state(ids))
    success = gen.check_success(build_state(ids))


    diffs = [("the total", total.detach().float().cpu(), total_cpu[ids])]
    diffs += [("term '{}'".format(k), terms[k].detach().float().cpu(), terms_cpu[k][ids]) for k in terms_cpu]
    for label, small, full in diffs:
        err = (small - full).abs().max().item()
        if (not err <= BATCH_TOL):
            raise CheckFailed("batch_size", "With a batch of {}, {} differs by {:.3g} from the same states "
                              "in the full batch. Each state's reward must depend only on that state: no "
                              "hardcoded batch size, .squeeze(), or statistics over the batch (mean, max).".format(n, label, err))


    if (not bool((success.detach().cpu() == success_cpu[ids]).all())):
        raise CheckFailed("batch_size", "With a batch of {}, check_success differs from the same states "
                          "in the full batch. Each state's result must depend only on that state.".format(n))
    return


def _batch_rows(groups, num_states):
    # batch of 1: an ordinary state; batch of 7: ordinary states plus one from each other group
    names = list(groups.keys())
    first = groups[names[0]][0]
    others = [groups[name][0] for name in names[1:]]
    used = set(others)
    extra = [i for i in range(first, num_states) if i not in used]


    rows = []
    for size in BATCH_SIZES:
        ids = others[:max(size - 1, 0)] if (size > 1) else []
        ids = extra[:size - len(ids)] + ids
        rows.append(ids[:size])
    return rows


def _find_failing_groups(fn, groups):
    if (len(groups) <= 1):
        return None


    failing = []
    for name, (start, end) in groups.items():
        try:
            fn(list(range(start, end)))
        except BaseException:
            failing.append(name)


    # only informative when some groups pass
    if (len(failing) == 0 or len(failing) == len(groups)):
        return None
    return failing


def _value_range(x):
    return (x.max() - x.min()).item()


def _summarize(x):
    return {"min": round(x.min().item(), 4), "max": round(x.max().item(), 4), "mean": round(x.mean().item(), 4)}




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


def _exc_text(e):
    if (isinstance(e, SystemExit)):
        return "the code called sys.exit({})".format("" if (e.code is None) else e.code)
    if (isinstance(e, SyntaxError)):
        return "{} (line {})".format(e.msg, e.lineno)
    text = str(e)
    return text if (text != "") else repr(e)


def _code_traceback(e, code_file, scrub):
    code_file = os.path.normcase(os.path.abspath(code_file))


    if (isinstance(e, SyntaxError) and e.text is not None):
        return ['File "{}", line {}'.format(os.path.basename(code_file), e.lineno), "    " + e.text.strip()]


    lines = []
    for frame in traceback.extract_tb(e.__traceback__):
        if (os.path.normcase(os.path.abspath(frame.filename)) == code_file):
            lines.append(('File "{}", line {}, in {}'.format(os.path.basename(code_file), frame.lineno, frame.name),
                          "    " + (frame.line or "").strip()))


    out = []
    for loc, src in lines[-MAX_CODE_FRAMES:]:
        out += [scrub(loc), scrub(src)]
    return out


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
