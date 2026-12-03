"""
Shared code for training generated task modules: the task registry, env configs, running
mimickit/run.py, the finished-run marker (run_info.json), and parsing MimicKit's log.txt.

Used by compare_models.py and the LLM loop. It imports nothing heavy (no torch), so it is cheap to
import from any script.

Paths in the registry, and paths written to disk, are relative to the repo root with "/" separators,
because run.py runs with the repo root as its working directory.
"""

import datetime
import hashlib
import json
import math
import os
import posixpath
import re
import subprocess
import sys
import time

MIMICKIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(MIMICKIT_DIR)

RUN_INFO_FILE = "run_info.json"
LOG_FILE = "log.txt"
LLM_SUCC_COL = "Llm_Succ_Frac"
HASH_LEN = 12 # same as generate.py and util/generated_task.py
TASK_CODE_PREFIX = "task_code_"       # util/generated_task.py names the saved copies
SUCCESS_CODE_PREFIX = "success_code_"

STATUS_FINISHED = "finished"
STATUS_FAILED = "failed"

TASKS = {
    "location": {
        "env_config": "data/envs/ase_hlc_location_llm_humanoid_sword_shield_env.yaml",
        "arg_file": "args/ase_hlc_location_llm_humanoid_sword_shield_args.txt",
        "bank_file": "data/task_code/state_banks/location.pt",
        "task_file": "mimickit/llm/tasks/location.txt",
        "yardstick": ["Loc_Succ_Rate", "Loc_Final_Dist", "Loc_Fall_Rate"],
        "llm_succ_col": LLM_SUCC_COL,
        "oracle_col": "Loc_Succ_Rate",
        "fall_col": "Loc_Fall_Rate", # the only yardstick column designer-mode feedback may show
        "ref_run_dir": "output/llm_ref/location/seed1",
    },
    "steering": {
        "env_config": "data/envs/ase_hlc_steering_llm_humanoid_sword_shield_env.yaml",
        "arg_file": "args/ase_hlc_steering_llm_humanoid_sword_shield_args.txt",
        "bank_file": "data/task_code/state_banks/steering.pt",
        "task_file": "mimickit/llm/tasks/steering.txt",
        "yardstick": ["Steer_Vel_Err", "Steer_Face_Err_Deg", "Steer_Both_Ok_Rate", "Steer_Fall_Rate"],
        "llm_succ_col": LLM_SUCC_COL,
        "oracle_col": "Steer_Both_Ok_Rate",
        "fall_col": "Steer_Fall_Rate",
        "ref_run_dir": "output/llm_ref/steering/seed1",
    },
}


def get_task(name):
    if (name not in TASKS):
        raise KeyError("unknown task {!r}, expected one of {}".format(name, ", ".join(sorted(TASKS))))
    return TASKS[name]


#####################################################################
###=============================paths=============================###
#####################################################################

def abs_path(path):
    # relative paths are relative to the repo root, not the current directory
    if (os.path.isabs(path)):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(REPO_DIR, path))

def rel_path(path):
    # relative to the repo root with "/"; a relative input is taken relative to the current directory
    if (path is None):
        return None
    return os.path.relpath(os.path.abspath(path), REPO_DIR).replace("\\", "/")

def _repo_rel(path):
    return rel_path(abs_path(path))


#####################################################################
###==========================env config===========================###
#####################################################################

def write_env_config(code_file, base_env_config, out_file, success_code_file=None):
    """
    A copy of the base env YAML with only the task_code_file line changed. With success_code_file,
    the success_code_file line is set too: replaced if the base has one, else added right after
    task_code_file. Without it, any success_code_file line in the base is left as it is.
    """
    with open(abs_path(base_env_config), "r", encoding="utf-8") as f:
        text = f.read()

    text = _set_yaml_line(text, "task_code_file", code_file, base_env_config)

    if (success_code_file is not None):
        if (re.search(r"^success_code_file:", text, flags=re.MULTILINE)):
            text = _set_yaml_line(text, "success_code_file", success_code_file, base_env_config)
        else:
            line = "success_code_file: {}".format(_yaml_path(success_code_file))
            text = re.sub(r"^(task_code_file:.*)$", lambda m: m.group(1) + "\n" + line, text,
                          count=1, flags=re.MULTILINE)

    out_file = abs_path(out_file)
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return

def _set_yaml_line(text, key, path, base_env_config):
    line = "{}: {}".format(key, _yaml_path(path))
    text, n = re.subn(r"^{}:.*$".format(re.escape(key)), lambda m: line, text, flags=re.MULTILINE)
    if (n != 1):
        raise ValueError("expected one {} line in {}, found {}".format(key, base_env_config, n))
    return text

def _yaml_path(path):
    """
    A path as a YAML value: repo-relative with "/" separators (a relative path is taken as
    relative to the repo root, like run.py's working directory), in single quotes with any ' doubled.
    In a single-quoted YAML string a backslash is an ordinary character, never an escape.
    """
    path = str(path)
    if (os.path.isabs(path)):
        try:
            path = rel_path(path)
        except ValueError:
            # another drive on Windows: keep it absolute
            path = os.path.normpath(path)
    path = posixpath.normpath(path.replace("\\", "/"))
    return "'{}'".format(path.replace("'", "''"))


#####################################################################
###============================training===========================###
#####################################################################

def build_train_cmd(arg_file, env_config, out_dir, num_envs, max_samples, rand_seed,
                    save_int_models=True, logger="tb", python=sys.executable):
    cmd = [python, "mimickit/run.py", "--mode", "train", "--arg_file", _repo_rel(arg_file),
           "--env_config", _repo_rel(env_config), "--num_envs", str(num_envs), "--visualize", "false",
           "--max_samples", str(max_samples), "--logger", logger, "--out_dir", _repo_rel(out_dir),
           "--rand_seed", str(rand_seed), "--save_int_models", "true" if save_int_models else "false"]
    return cmd

def run_training(cmd, log_file):
    # blocks until the process exits; stdout and stderr go to log_file, stdin is closed
    log_file = abs_path(log_file)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "w", encoding="utf-8") as f:
        try:
            proc = subprocess.run(cmd, cwd=REPO_DIR, stdout=f, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL)
        except OSError as e:
            f.write("could not start {}: {}\n".format(cmd[0], e))
            return -1
    return proc.returncode

def tail_file(path, n_lines=40, max_bytes=65536):
    # the last lines of a text file; carriage returns (log.txt rows, progress bars) count as line breaks
    path = abs_path(path)
    if (not os.path.isfile(path)):
        return ""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - max_bytes))
        data = f.read()
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.rstrip("\n").split("\n")
    return "\n".join(lines[-n_lines:])

def train_module(code_file, task, out_dir, env_file, log_file, num_envs, max_samples, rand_seed,
                 save_int_models=True, success_code_file=None):
    """
    Trains one task module and writes run_info.json into out_dir. It doesn't skip finished runs
    (callers check is_run_finished first), and it never raises for a failed run: a nonzero exit code,
    a process that can't start, or a run with no log rows is recorded as failed with the log tail.
    success_code_file is a fixed check_success that the env uses in place of the module's own.
    """
    t = get_task(task)
    out_dir = abs_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # run.py doesn't clear out_dir, so a marker from an earlier attempt must go first
    info_file = os.path.join(out_dir, RUN_INFO_FILE)
    if (os.path.isfile(info_file)):
        os.remove(info_file)

    write_env_config(code_file, t["env_config"], env_file, success_code_file=success_code_file)
    cmd = build_train_cmd(t["arg_file"], env_file, out_dir, num_envs, max_samples, rand_seed,
                          save_int_models=save_int_models)

    started = _now()
    start = time.time()
    returncode = run_training(cmd, log_file)
    seconds = time.time() - start

    final = final_row(read_log(out_dir))
    if (returncode == 0 and final is not None):
        status, error = STATUS_FINISHED, None
    else:
        if (returncode == -1):
            reason = "the training process could not start"
        elif (returncode != 0):
            reason = "exit code {}".format(returncode)
        else:
            reason = "exit code 0 but {} has no rows".format(LOG_FILE)
        status, error = STATUS_FAILED, reason + "\n" + tail_file(log_file)

    info = {"status": status, "returncode": returncode, "task": task,
            "code_file": _repo_rel(code_file), "code_hash": code_hash(code_file),
            "saved_hashes": saved_code_hashes(out_dir),
            "success_code_file": _repo_rel(success_code_file) if (success_code_file is not None) else None,
            "success_hash": code_hash(success_code_file) if (success_code_file is not None) else None,
            "saved_success_hashes": saved_success_hashes(out_dir),
            "samples": _samples(final),
            "max_samples": max_samples, "seconds": round(seconds, 1), "hours": round(seconds / 3600.0, 3),
            "started": started, "ended": _now(), "cmd": cmd,
            "out_dir": _repo_rel(out_dir), "env_file": _repo_rel(env_file), "log_file": _repo_rel(log_file),
            "error": error}
    write_run_info(out_dir, info)
    return info

def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")

def _samples(row):
    val = None if (row is None) else row.get("Samples")
    return int(val) if (val is not None and math.isfinite(val)) else None


#####################################################################
###=======================finished-run marker======================###
#####################################################################

def code_hash(code_file):
    with open(abs_path(code_file), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:HASH_LEN]

def saved_code_hashes(out_dir):
    # the hashes of the task_code_<hash>.py copies the LLM env saved into a run folder
    return _saved_hashes(out_dir, TASK_CODE_PREFIX)

def saved_success_hashes(out_dir):
    # the hashes of the success_code_<hash>.py copies (a fixed success check) the LLM env saved
    return _saved_hashes(out_dir, SUCCESS_CODE_PREFIX)

def _saved_hashes(out_dir, prefix):
    out_dir = abs_path(out_dir)
    if (not os.path.isdir(out_dir)):
        return []
    return sorted(f[len(prefix):-len(".py")] for f in os.listdir(out_dir)
                  if (f.startswith(prefix) and f.endswith(".py")))

def write_run_info(out_dir, info):
    path = os.path.join(abs_path(out_dir), RUN_INFO_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    os.replace(tmp, path)
    return

def read_run_info(out_dir):
    path = os.path.join(abs_path(out_dir), RUN_INFO_FILE)
    if (not os.path.isfile(path)):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except ValueError:
        return None

def is_run_finished(out_dir):
    info = read_run_info(out_dir)
    return info is not None and info.get("status") == STATUS_FINISHED


#####################################################################
###============================log.txt============================###
#####################################################################

def read_log(path):
    """
    Parses MimicKit's text log (util/logger.py): a header row, then one row per logged iteration,
    columns padded to 25 characters and rows separated by "\\r". Takes a run folder or the log file.
    Returns a list of {column: float} with every column; a value that doesn't parse becomes nan.
    """
    path = abs_path(path)
    if (os.path.isdir(path)):
        path = os.path.join(path, LOG_FILE)
    if (not os.path.isfile(path)):
        return []
    with open(path, "r", encoding="utf-8") as f:
        lines = [l for l in f.read().splitlines() if l.strip() != ""]
    if (len(lines) < 2):
        return []
    header = lines[0].split()
    return [{k: _to_float(v) for k, v in zip(header, l.split())} for l in lines[1:]]

def final_row(rows):
    return rows[-1] if (len(rows) > 0) else None

def series(rows, column):
    # (iteration, value) for every row that has the column
    return [(int(r["Iteration"]), r[column]) for r in rows if (column in r and "Iteration" in r)]

def _to_float(s):
    try:
        return float(s)
    except ValueError:
        return math.nan
