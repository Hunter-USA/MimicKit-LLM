"""
Compares models for writing task modules: samples per model through generate_until_pass, then a
few passing modules per model trained in the LLM env. Run from the repo root:

    python mimickit/llm/compare_models.py --stage generate --run_name location_v1
    python mimickit/llm/compare_models.py --stage report --run_name location_v1
    python mimickit/llm/compare_models.py --stage train --run_name location_v1
    python mimickit/llm/compare_models.py --stage report --run_name location_v1

Outputs go to output/model_compare/<run_name>/. Generate and train skip work that is already done,
so rerunning a stage continues it.
"""

import argparse
import concurrent.futures
import datetime
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time

MIMICKIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(MIMICKIT_DIR)
if (MIMICKIT_DIR not in sys.path):
    sys.path.insert(0, MIMICKIT_DIR)

import llm.generate as generate

OUT_ROOT = os.path.join(REPO_DIR, "output", "model_compare")
DEFAULT_MODELS = "claude-haiku-5-5,claude-sonnet-5-5"
DEFAULT_TASK_FILE = os.path.join(MIMICKIT_DIR, "llm", "tasks", "location.txt")
DEFAULT_BANK_FILE = os.path.join(REPO_DIR, "data", "task_code", "state_banks", "location.pt")

ENV_CONFIG = "data/envs/ase_hlc_location_llm_humanoid_sword_shield_env.yaml"
ARG_FILE = "args/ase_hlc_location_llm_humanoid_sword_shield_args.txt"
REF_RUN_DIR = os.path.join(REPO_DIR, "output", "llm_ref", "location", "seed1")

RESULTS_FILE = "results.jsonl"
RUNS_FILE = "runs.json"
TRAIN_PER_MODEL = 2
LOG_ITERS = [50, 100, 150]


def main(argv):
    parser = argparse.ArgumentParser(description="Compare models for writing task modules.")
    parser.add_argument("--stage", required=True, choices=["generate", "train", "report"])
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--models", default=DEFAULT_MODELS, help="comma separated")
    parser.add_argument("--samples", type=int, default=20, help="per model")
    parser.add_argument("--max_attempts", type=int, default=generate.DEFAULT_MAX_ATTEMPTS)
    parser.add_argument("--effort", default=generate.DEFAULT_EFFORT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max_cost", type=float, default=5.0, help="USD, for the whole run")
    parser.add_argument("--task_file", default=DEFAULT_TASK_FILE)
    parser.add_argument("--bank_file", default=DEFAULT_BANK_FILE)
    parser.add_argument("--picks", nargs="*", default=None,
                        help="modules to train, e.g. claude-haiku-5-5:3,7 claude-sonnet-5-5:0,1")
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--max_samples", type=int, default=100000000)
    parser.add_argument("--rand_seed", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="train again even if a run finished")
    args = parser.parse_args(argv[1:])

    args.models = [m.strip() for m in args.models.split(",") if m.strip() != ""]
    args.run_dir = os.path.join(OUT_ROOT, args.run_name)

    if (args.stage == "generate"):
        stage_generate(args)
    elif (args.stage == "train"):
        stage_train(args)
    else:
        stage_report(args)
    return 0


#####################################################################
###===========================generate============================###
#####################################################################

def stage_generate(args):
    os.makedirs(args.run_dir, exist_ok=True)
    with open(args.task_file, "r", encoding="utf-8") as f:
        task_text = f.read()

    rows = load_results(args.run_dir)
    done = {(r["model"], r["sample"]) for r in rows}
    state = {"spent": sum((r["cost"] or 0.0) for r in rows)}
    lock = threading.Lock()

    with open(os.path.join(args.run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"date": datetime.datetime.now().isoformat(timespec="seconds"),
                   "models": args.models, "samples": args.samples, "max_attempts": args.max_attempts,
                   "effort": args.effort, "task_file": _rel(args.task_file), "task_text": task_text,
                   "bank_file": _rel(args.bank_file), "template_file": _rel(generate.TEMPLATE_FILE),
                   "system_prompt": generate.SYSTEM_PROMPT, "max_tokens": generate.MAX_TOKENS,
                   "anthropic_version": _sdk_version()}, f, indent=2)

    # interleaved, so a cost cap cuts both models evenly
    jobs = [(s, m) for s in range(args.samples) for m in args.models if ((m, s) not in done)]
    print("{} samples to run, {} already done, ${:.3f} spent so far".format(len(jobs), len(done), state["spent"]))
    if (len(jobs) == 0):
        return

    client = generate.make_client()

    def run_job(sample, model):
        with lock:
            if (state["spent"] >= args.max_cost):
                return None

        out_dir = os.path.join(args.run_dir, model, "s{:02d}".format(sample))
        rec = generate.generate_until_pass(client, model, task_text, args.bank_file, out_dir,
                                           max_attempts=args.max_attempts, effort=args.effort)
        rec["sample"] = sample
        rec["effort"] = args.effort
        rec["max_attempts"] = args.max_attempts
        rec["final_code_file"] = _rel(rec["final_code_file"])
        for a in rec["attempt_records"]:
            a["code_file"] = _rel(a["code_file"])

        with lock:
            state["spent"] += rec["cost"] or 0.0
            with open(os.path.join(args.run_dir, RESULTS_FILE), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            checks = [a["check"] or "pass" for a in rec["attempt_records"]]
            print("[{} s{:02d}] {} after {} attempt(s) {}  ${:.4f}  {:.0f}s  (total ${:.3f})".format(
                model, sample, rec["status"], rec["attempts"], checks, rec["cost"] or 0.0,
                rec["seconds"], state["spent"]), flush=True)
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(run_job, s, m) for s, m in jobs]
        try:
            for fut in concurrent.futures.as_completed(futures):
                fut.result()
        except BaseException:
            for fut in futures:
                fut.cancel()
            raise

    if (state["spent"] >= args.max_cost):
        print("Stopped at the cost cap: ${:.3f} >= ${:.2f}".format(state["spent"], args.max_cost))
    return


#####################################################################
###=============================train=============================###
#####################################################################

def stage_train(args):
    rows = load_results(args.run_dir)
    picks = _parse_picks(args.picks) if (args.picks is not None) else _default_picks(rows, args.models)

    train_dir = os.path.join(args.run_dir, "train")
    os.makedirs(os.path.join(train_dir, "configs"), exist_ok=True)
    os.makedirs(os.path.join(train_dir, "logs"), exist_ok=True)
    runs = _load_runs(train_dir)

    for model, sample in picks:
        row = next((r for r in rows if (r["model"] == model and r["sample"] == sample)), None)
        if (row is None or row["status"] != generate.STATUS_PASSED):
            raise ValueError("{} s{:02d} has no passing module".format(model, sample))

        name = "{}_s{:02d}".format(model, sample)
        if (runs.get(name, {}).get("returncode") == 0 and not args.force):
            print("{}: already trained, skipping".format(name))
            continue

        out_dir = os.path.join(train_dir, name)
        env_file = os.path.join(train_dir, "configs", name + "_env.yaml")
        _write_env_config(row["final_code_file"], env_file)

        cmd = [sys.executable, "mimickit/run.py", "--mode", "train", "--arg_file", ARG_FILE,
               "--env_config", _rel(env_file), "--num_envs", str(args.num_envs), "--visualize", "false",
               "--max_samples", str(args.max_samples), "--logger", "tb", "--out_dir", _rel(out_dir),
               "--rand_seed", str(args.rand_seed), "--save_int_models", "true"]
        log_file = os.path.join(train_dir, "logs", name + ".txt")
        print("{}: training {} ({})".format(name, row["final_code_file"], row["final_hash"]), flush=True)

        start = time.time()
        with open(log_file, "w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=REPO_DIR, stdout=f, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL)

        runs[name] = {"model": model, "sample": sample, "code_file": row["final_code_file"],
                      "code_hash": row["final_hash"], "out_dir": _rel(out_dir), "log_file": _rel(log_file),
                      "returncode": proc.returncode, "hours": round((time.time() - start) / 3600.0, 3)}
        with open(os.path.join(train_dir, RUNS_FILE), "w", encoding="utf-8") as f:
            json.dump(runs, f, indent=2)
        print("{}: exit code {} after {:.2f} h".format(name, proc.returncode, runs[name]["hours"]), flush=True)
    return

def _default_picks(rows, models):
    # the first passing samples in sample order, chosen before anyone reads the code
    picks = []
    for model in models:
        passed = sorted(r["sample"] for r in rows if (r["model"] == model and r["status"] == generate.STATUS_PASSED))
        picks += [(model, s) for s in passed[:TRAIN_PER_MODEL]]
    return picks

def _parse_picks(items):
    picks = []
    for item in items:
        model, samples = item.rsplit(":", 1)
        picks += [(model, int(s)) for s in samples.split(",") if s.strip() != ""]
    return picks

def _write_env_config(code_file, env_file):
    with open(os.path.join(REPO_DIR, ENV_CONFIG), "r", encoding="utf-8") as f:
        text = f.read()
    line = 'task_code_file: "{}"'.format(code_file.replace("\\", "/"))
    text, n = re.subn(r"^task_code_file:.*$", line, text, flags=re.MULTILINE)
    if (n != 1):
        raise ValueError("expected one task_code_file line in {}, found {}".format(ENV_CONFIG, n))
    with open(env_file, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return

def _load_runs(train_dir):
    path = os.path.join(train_dir, RUNS_FILE)
    if (not os.path.isfile(path)):
        return dict()
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


#####################################################################
###============================report=============================###
#####################################################################

def stage_report(args):
    rows = load_results(args.run_dir)
    if (len(rows) == 0):
        print("No results in {}".format(args.run_dir))
        return
    models = [m for m in args.models if any(r["model"] == m for r in rows)]
    runs = _load_runs(os.path.join(args.run_dir, "train"))

    summary = _summary_lines(args, rows, models, runs)
    with open(os.path.join(args.run_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary) + "\n")

    review = _review_lines(args, rows, models, runs)
    with open(os.path.join(args.run_dir, "review.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(review) + "\n")

    print("\n".join(summary))
    print("\nWrote {} and {}".format(_rel(os.path.join(args.run_dir, "summary.md")),
                                     _rel(os.path.join(args.run_dir, "review.md"))))
    return

def _summary_lines(args, rows, models, runs):
    max_attempts = max(r["max_attempts"] for r in rows)
    lines = ["# Model comparison: {}".format(args.run_name), ""]
    lines += ["Effort {}, up to {} attempts per sample.".format(
        ", ".join(sorted({r["effort"] for r in rows})), max_attempts), ""]

    lines += ["## Generation", ""]
    lines += ["| Model | Samples | First draft passes | Passed within {} | Mean retries to pass | Refused | API errors "
              "| Cost | Cost per passing module | Median API s per attempt | Mean output tokens per attempt |".format(max_attempts),
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for model in models:
        mr = [r for r in rows if (r["model"] == model)]
        n = len(mr)
        passed = [r for r in mr if (r["status"] == generate.STATUS_PASSED)]
        first = sum(1 for r in mr if r["first_pass"])
        retries = [r["attempts"] - 1 for r in passed]
        attempts = [a for r in mr for a in r["attempt_records"]]
        cost = sum((r["cost"] or 0.0) for r in mr)
        lines.append("| {} | {} | {} ({:.0%}) | {} ({:.0%}) | {} | {} | {} | ${:.3f} | {} | {:.0f} | {:.0f} |".format(
            model, n, first, first / n, len(passed), len(passed) / n,
            "{:.2f}".format(statistics.mean(retries)) if retries else "-",
            sum(1 for r in mr if (r["status"] == generate.STATUS_REFUSED)),
            sum(1 for r in mr if (r["status"] == generate.STATUS_API_ERROR)),
            cost, "${:.4f}".format(cost / len(passed)) if passed else "-",
            statistics.median(a["api_seconds"] for a in attempts) if attempts else 0,
            statistics.mean(a["usage"]["output_tokens"] for a in attempts) if attempts else 0))

    lines += ["", "Failed attempts by check:", ""]
    for model in models:
        counts = dict()
        for r in rows:
            if (r["model"] == model):
                for a in r["attempt_records"]:
                    if (not a["ok"]):
                        counts[a["check"]] = counts.get(a["check"], 0) + 1
        desc = ", ".join("{} {}".format(k, v) for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
        lines.append("- {}: {}".format(model, desc if desc else "none"))

    lines += ["", "## Training", ""]
    if (len(runs) == 0):
        lines.append("No training runs yet.")
        return lines

    cols = ["Loc_Succ_Rate @{}".format(i) for i in LOG_ITERS] + ["Final Loc_Succ_Rate", "Final Loc_Fall_Rate",
                                                                "Final Loc_Final_Dist", "Samples", "Hours", "Trained hash"]
    lines += ["| Run | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    entries = [("reference (llm_ref seed1)", REF_RUN_DIR, None, None)]
    entries += [(name, os.path.join(REPO_DIR, run["out_dir"]), run, run["code_hash"]) for name, run in sorted(runs.items())]
    for name, out_dir, run, code_hash in entries:
        lines.append("| {} | {} |".format(name, " | ".join(_train_cells(out_dir, run, code_hash))))
    return lines

def _train_cells(out_dir, run, code_hash):
    n_cols = len(LOG_ITERS) + 6
    log_rows = _read_log(os.path.join(out_dir, "log.txt"))
    if (len(log_rows) == 0):
        status = "no log" if (run is None or run.get("returncode") == 0) else "exit {}".format(run["returncode"])
        return [status] + ["-"] * (n_cols - 1)

    def val(row, key, fmt="{:.3f}"):
        return fmt.format(float(row[key])) if (row is not None and key in row) else "-"

    by_iter = {int(r["Iteration"]): r for r in log_rows}
    final = log_rows[-1]
    cells = [val(by_iter.get(i), "Loc_Succ_Rate") for i in LOG_ITERS]
    cells += [val(final, "Loc_Succ_Rate"), val(final, "Loc_Fall_Rate"), val(final, "Loc_Final_Dist"),
              "{:.1f}M".format(float(final["Samples"]) / 1e6), val(final, "Wall_Time", "{:.2f}")]

    saved = sorted(f[len("task_code_"):-len(".py")] for f in os.listdir(out_dir)
                   if (f.startswith("task_code_") and f.endswith(".py")))
    if (code_hash is None):
        cells.append(", ".join(saved) if saved else "-")
    else:
        cells.append("matches" if (saved == [code_hash]) else "MISMATCH {}".format(saved))
    if (run is not None and run.get("returncode") not in (0, None)):
        cells[-1] += " (exit {})".format(run["returncode"])
    return cells

def _read_log(path):
    if (not os.path.isfile(path)):
        return []
    with open(path, "r", encoding="utf-8") as f:
        lines = [l for l in f.read().splitlines() if l.strip() != ""]
    if (len(lines) < 2):
        return []
    header = lines[0].split()
    return [dict(zip(header, l.split())) for l in lines[1:]]

def _review_lines(args, rows, models, runs):
    trained = {(run["model"], run["sample"]) for run in runs.values()}
    lines = ["# Modules to review: {}".format(args.run_name), "",
             "Does each module reward moving toward the target at about 1 m/s and facing it?", ""]

    for model in models:
        lines += ["## {}".format(model), ""]
        for r in sorted((r for r in rows if (r["model"] == model)), key=lambda r: r["sample"]):
            sample_dir = os.path.join(args.run_dir, model, "s{:02d}".format(r["sample"]))
            title = "### s{:02d}: {} after {} attempt(s)".format(r["sample"], r["status"], r["attempts"])
            if ((model, r["sample"]) in trained):
                title += " (trained)"
            lines += [title, ""]
            lines.append("Attempts: " + "; ".join("{} {}".format(a["attempt"], a["check"] or "passed")
                                                 for a in r["attempt_records"]))

            # the passing attempt, else the last one with code
            shown = next((a for a in reversed(r["attempt_records"]) if a["ok"]), None)
            if (shown is None):
                shown = next((a for a in reversed(r["attempt_records"]) if a["code_file"]), None)
            if (shown is None):
                lines += ["", "No code.", ""]
                continue

            check = _load_json(os.path.join(sample_dir, "attempt_{}_check.json".format(shown["attempt"])))
            stats = (check or {}).get("stats", {})
            if ("terms" in stats):
                lines.append("")
                lines.append("Terms on the bank (min / max / mean): " + "; ".join(
                    "{} {:.3f} / {:.3f} / {:.3f}".format(k, v["min"], v["max"], v["mean"]) for k, v in stats["terms"].items()))
                t = stats["total"]
                lines.append("Total: {:.3f} / {:.3f} / {:.3f}".format(t["min"], t["max"], t["mean"]))
            if ("success_frac_by_group" in stats):
                lines.append("Success rate by state group: " + ", ".join(
                    "{} {:.2f}".format(k, v) for k, v in stats["success_frac_by_group"].items()))
            if (not shown["ok"]):
                lines += ["", "Last failure:", "", "```", shown["message"] or "", "```"]

            with open(os.path.join(REPO_DIR, shown["code_file"]), "r", encoding="utf-8") as f:
                code = f.read()
            lines += ["", "{} (sha256 {})".format(shown["code_file"], shown["code_hash"]), "",
                      "```python", code.rstrip(), "```", ""]
    return lines


#####################################################################
###============================helpers============================###
#####################################################################

def load_results(run_dir):
    path = os.path.join(run_dir, RESULTS_FILE)
    if (not os.path.isfile(path)):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip() != ""]

def _load_json(path):
    if (not os.path.isfile(path)):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _rel(path):
    if (path is None):
        return None
    return os.path.relpath(os.path.abspath(path), REPO_DIR).replace("\\", "/")

def _sdk_version():
    try:
        import anthropic
        return anthropic.__version__
    except ImportError:
        return None

if __name__ == "__main__":
    sys.exit(main(sys.argv))
