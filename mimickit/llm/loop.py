"""
The LLM reward-writing loop. The design is in mimickit/llm/loop_design.md. Run from the repo root:

    python mimickit/llm/loop.py --task location --model claude-haiku-5-5 --run_name loc_designer_1 \\
        --rand_seed 1001 --final_seed 1

Step 0 freezes one check_success and asks the designer to approve it. Each round, the LLM writes K
candidate rewards paired with that check, each passing candidate is trained for screen_samples
and scored, and the best so far is kept and fed back. The best then gets one final run, and one row
is appended to output/loop/<task>/results.csv.

Everything goes to output/loop/<task>/<run_name>/. state.json is rewritten after every step and
each piece of work is skipped if its result is already on disk, so rerunning the same command
resumes after a crash or reboot.
"""

import argparse
import concurrent.futures
import csv
import datetime
import hashlib
import json
import math
import os
import shutil
import sys
import threading

MIMICKIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(MIMICKIT_DIR)
if (MIMICKIT_DIR not in sys.path):
    sys.path.insert(0, MIMICKIT_DIR)

import llm.generate as generate
import llm.providers as providers
import llm.runs as run_lib
import llm.summarize as summarize

OUT_ROOT = os.path.join(REPO_DIR, "output", "loop")
CONFIG_FILE = "config.json"
STATE_FILE = "state.json"
LOG_FILE = "loop_log.txt"
RECORD_FILE = "record.json"
FEEDBACK_FILE = "feedback.txt"
SUCCESS_FILE = "success.py"
RESULTS_FILE = "results.csv"
HASH_LEN = 12

MODE_DESIGNER = summarize.MODE_DESIGNER
MODE_ORACLE = summarize.MODE_ORACLE

DEFAULT_ROUNDS = 3
DEFAULT_CANDIDATES = 4
DEFAULT_SCREEN_SAMPLES = 100000000
DEFAULT_FINAL_SAMPLES = 1000000000

# step 0
S0_PENDING = "pending"
S0_APPROVED = "approved"
S0_AUTO = "auto_accepted"

# candidates and the final run
GEN_SKIPPED = "skipped_cost_cap"
TRAIN_FINISHED = "finished"
TRAIN_FAILED = "failed"
TRAIN_HASH_MISMATCH = "hash_mismatch"
TRAIN_NO_SCORE = "no_score"
TRAIN_NOT_TRAINED = "not_trained"
TRAIN_NOT_SCREENED = "not_screened"
FINAL_STARTED = "started"
FINAL_NO_BEST = "no_best"

STOPPED_COST_CAP = "cost_cap"

# inputs that must match when a loop is resumed; rounds and max_cost have their own rules, the rest
# (workers, auto_approve, max_step0_tries) only change how the loop runs
FIXED_INPUTS = ["task", "model", "feedback_mode", "candidates", "screen_samples", "final_samples",
                "rand_seed", "final_seed", "num_envs", "max_attempts", "effort"]
FIXED_HASHES = ["template_hash", "task_text_hash", "bank_hash"]


class LoopError(Exception):
    pass

class LoopQuit(Exception):
    pass


#####################################################################
###==============================cli==============================###
#####################################################################

def parse_args(argv):
    parser = argparse.ArgumentParser(description="The LLM reward-writing loop (mimickit/llm/loop_design.md).")
    parser.add_argument("--task", required=True, choices=sorted(run_lib.TASKS))
    parser.add_argument("--model", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--feedback_mode", choices=summarize.MODES, default=MODE_DESIGNER)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES, help="per round")
    parser.add_argument("--screen_samples", type=int, default=DEFAULT_SCREEN_SAMPLES)
    parser.add_argument("--final_samples", type=int, default=DEFAULT_FINAL_SAMPLES)
    parser.add_argument("--rand_seed", type=int, default=1, help="seed of the screening runs")
    parser.add_argument("--final_seed", type=int, default=None, help="seed of the final run (default: rand_seed)")
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--max_cost", type=float, default=5.0, help="USD of generation, step 0 included")
    parser.add_argument("--max_attempts", type=int, default=generate.DEFAULT_MAX_ATTEMPTS)
    parser.add_argument("--effort", default=generate.DEFAULT_EFFORT)
    parser.add_argument("--workers", type=int, default=4, help="parallel generations")
    parser.add_argument("--auto_approve", action="store_true", help="accept the step-0 success check without review")
    parser.add_argument("--max_step0_tries", type=int, default=3)
    parser.add_argument("--out_root", default=OUT_ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if (args.final_seed is None):
        args.final_seed = args.rand_seed
    args.out_root = run_lib.abs_path(args.out_root)   # relative to the repo root, like every other path
    if (args.rounds < 1 or args.candidates < 1):
        parser.error("--rounds and --candidates must be at least 1")
    return args

def main(argv):
    args = parse_args(argv)
    try:
        Loop(args).run()
    except LoopQuit as e:
        print(str(e))
        return 0
    except LoopError as e:
        print("Loop stopped: {}".format(e))
        return 1
    return 0


#####################################################################
###=============================loop==============================###
#####################################################################

class Loop():
    def __init__(self, args, clients=None, approve_fn=None, log_fn=None):
        """
        clients: {provider: client}, made on first use if None.
        approve_fn(info) -> "a" | "r" | "q" asks the designer about a step-0 check; None prompts on the
        terminal, or auto-accepts with --auto_approve or when stdin isn't a terminal.
        log_fn(line) also receives every log line (tests).
        """
        self.args = args
        self.task = run_lib.get_task(args.task)
        self.mode = args.feedback_mode
        self.score_col = run_lib.LLM_SUCC_COL if (self.mode == MODE_DESIGNER) else self.task["oracle_col"]
        self.screen = not (args.rounds == 1 and args.candidates == 1)

        self.task_dir = os.path.join(args.out_root, args.task)
        self.run_dir = os.path.join(self.task_dir, args.run_name)
        self.csv_file = os.path.join(self.task_dir, RESULTS_FILE)
        self.bank_file = run_lib.abs_path(self.task["bank_file"])
        with open(run_lib.abs_path(self.task["task_file"]), "r", encoding="utf-8") as f:
            self.task_text = f.read()

        self._clients = dict(clients) if (clients is not None) else dict()
        self._approve_fn = approve_fn
        self._log_fn = log_fn
        self._lock = threading.Lock()
        self.state = None
        return

    def run(self):
        os.makedirs(self.run_dir, exist_ok=True)
        self.state = self._load_state()
        self._check_config()

        if (self.screen and self.args.final_seed == self.args.rand_seed):
            self.log("Warning: the final run repeats the screening seed ({}). The convention is "
                     "--rand_seed 1000+s --final_seed s.".format(self.args.rand_seed))

        # a raised cost cap lets a stopped loop go on, as long as the final run hasn't started
        if (self.state["stopped"] == STOPPED_COST_CAP and self.state["final"] is None
                and self._spent() < self.args.max_cost):
            self.state["stopped"] = None

        self._step0()
        for r in range(1, self.args.rounds + 1):
            if (self.state["stopped"] is not None):
                break
            self._round(r)
        self._final()
        self._write_csv()
        self._print_summary()
        return self.state

    #################### config and state ####################

    def _hashes(self):
        return {"template_hash": _file_hash(generate.TEMPLATE_FILE),
                "task_text_hash": hashlib.sha256(self.task_text.encode("utf-8")).hexdigest()[:HASH_LEN],
                "bank_hash": _file_hash(self.bank_file)}

    def _check_config(self):
        path = os.path.join(self.run_dir, CONFIG_FILE)
        inputs = {k: getattr(self.args, k) for k in FIXED_INPUTS}
        hashes = self._hashes()
        old = _load_json(path)
        versions = providers.sdk_versions()
        invocation = {"date": _now(), "rounds": self.args.rounds, "max_cost": self.args.max_cost,
                      "anthropic_version": versions["anthropic"], "openai_version": versions["openai"]}

        if (old is None):
            config = {"inputs": inputs, "hashes": hashes, "rounds": self.args.rounds,
                      "task_file": self.task["task_file"], "bank_file": self.task["bank_file"],
                      "template_file": run_lib.rel_path(generate.TEMPLATE_FILE), "invocations": []}
        else:
            changed = [k for k in FIXED_INPUTS if (old["inputs"].get(k) != inputs[k])]
            changed += [k for k in FIXED_HASHES if (old["hashes"].get(k) != hashes[k])]
            if (len(changed) > 0):
                raise LoopError("{} differs from this run's config.json in: {}. Use a new --run_name.".format(
                    self.args.run_name, ", ".join(changed)))

            old_rounds = old["rounds"]
            if (self.args.rounds != old_rounds):
                if (self.state["final"] is not None):
                    raise LoopError("the final run has started; use a new --run_name to run more rounds")
                if (self.args.rounds < old_rounds):
                    raise LoopError("--rounds can only go up ({} -> {})".format(old_rounds, self.args.rounds))
                if (not self.state.get("screened", True)):
                    raise LoopError("a zero-shot loop (1 round x 1 candidate) can't be extended; use a new --run_name")
            config = dict(old, rounds=self.args.rounds)

        self.hashes = hashes
        config["invocations"].append(invocation)
        _write_json(path, config)
        if ("screened" not in self.state):
            self.state["screened"] = self.screen
            self._save()
        return

    def _load_state(self):
        state = _load_json(os.path.join(self.run_dir, STATE_FILE))
        if (state is not None):
            return state
        return {"step0": {"status": S0_PENDING, "tries": 0, "success_file": None, "success_hash": None,
                          "check_stats": None, "cost": 0.0, "pending": None, "rejected": []},
                "rounds": [], "best": None, "final": None, "stopped": None, "csv_written": False}

    def _save(self):
        self.state["spent"] = self._spent()
        self.state["updated"] = _now()
        _write_json(os.path.join(self.run_dir, STATE_FILE), self.state)
        return

    def _spent(self):
        total = self.state["step0"]["cost"]
        for rnd in self.state["rounds"]:
            total += sum((c.get("cost") or 0.0) for c in rnd["candidates"])
        return total

    def log(self, line):
        print(line, flush=True)
        with open(os.path.join(self.run_dir, LOG_FILE), "a", encoding="utf-8") as f:
            f.write("{} {}\n".format(_now(), line))
        if (self._log_fn is not None):
            self._log_fn(line)
        return

    def _client(self):
        provider = providers.provider_of(self.args.model)
        if (provider not in self._clients):
            self._clients[provider] = providers.make_client(provider)
        return self._clients[provider]

    #################### step 0 ####################

    def _step0(self):
        s0 = self.state["step0"]
        if (s0["status"] in (S0_APPROVED, S0_AUTO)):
            return

        while True:
            if (s0["pending"] is None):
                if (s0["tries"] >= self.args.max_step0_tries):
                    raise LoopError("step 0: no approved success check after {} tries".format(s0["tries"]))
                if (self._spent() >= self.args.max_cost):
                    raise LoopError("step 0: the cost cap (${:.2f}) was reached before a success check was "
                                    "approved".format(self.args.max_cost))
                n = s0["tries"] + 1
                out_dir = os.path.join(self.run_dir, "success", "try_{}".format(n))
                self.log("step 0, try {}: generating check_success".format(n))
                rec = self._load_or_generate(out_dir, lambda: generate.generate_success_until_pass(
                    self._client(), self.args.model, self.task_text, self.bank_file, out_dir,
                    max_attempts=self.args.max_attempts, effort=self.args.effort))
                s0["tries"] = n
                s0["cost"] += rec["cost"] or 0.0
                if (rec["status"] != generate.STATUS_PASSED):
                    self.log("step 0, try {}: {} after {} attempt(s)".format(n, rec["status"], rec["attempts"]))
                    self._save()
                    continue
                check = _load_json(os.path.join(out_dir, "attempt_{}_check.json".format(rec["attempts"]))) or {}
                s0["pending"] = {"try": n, "code_file": run_lib.rel_path(rec["final_code_file"]),
                                 "hash": rec["final_hash"], "check_stats": check.get("stats")}
                self._save()

            pending = s0["pending"]
            self._show_success(pending)
            decision, how = self._ask_approval(pending)
            if (decision == "a"):
                success_file = os.path.join(self.run_dir, "success", SUCCESS_FILE)
                shutil.copyfile(run_lib.abs_path(pending["code_file"]), success_file)
                s0.update({"status": how, "success_file": run_lib.rel_path(success_file),
                           "success_hash": _file_hash(success_file), "check_stats": pending["check_stats"],
                           "pending": None, "approved_at": _now()})
                if (how == S0_AUTO):
                    self.log("success check auto-accepted without review (sha256 {})".format(s0["success_hash"]))
                else:
                    self.log("success check approved (sha256 {})".format(s0["success_hash"]))
                self._save()
                return
            if (decision == "r"):
                s0["rejected"].append(pending["hash"])
                s0["pending"] = None
                self.log("step 0, try {}: rejected by the designer".format(pending["try"]))
                self._save()
                continue
            self._save()
            raise LoopQuit("Quit at step 0; rerun the same command to review the check again.")

    def _show_success(self, pending):
        with open(run_lib.abs_path(pending["code_file"]), "r", encoding="utf-8") as f:
            src = f.read()
        stats = pending.get("check_stats") or {}
        by_group = stats.get("success_frac_by_group") or {}
        lines = ["", "=" * 72, "Step 0, try {}: success check {} (sha256 {})".format(
                    pending["try"], pending["code_file"], pending["hash"]), "=" * 72, src.rstrip(), "-" * 72,
                 "check_success is true on {} of the state bank. By group:".format(_fmt(stats.get("success_frac")))]
        lines += ["  {:<18} {}".format(g, _fmt(v)) for g, v in by_group.items()]
        lines.append("-" * 72)
        for line in lines:
            self.log(line)
        return

    def _ask_approval(self, pending):
        if (self._approve_fn is not None):
            return self._approve_fn(pending), S0_APPROVED
        if (self.args.auto_approve or not sys.stdin.isatty()):
            return "a", S0_AUTO
        while True:
            answer = input("[a]pprove / [r]egenerate / [q]uit: ").strip().lower()[:1]
            if (answer in ("a", "r", "q")):
                return answer, S0_APPROVED

    #################### rounds ####################

    def _round(self, r):
        rnd = self._get_round(r)
        if (rnd.get("done")):
            return
        if (self._spent() >= self.args.max_cost and not any(c["gen_status"] for c in rnd["candidates"])):
            self.state["stopped"] = STOPPED_COST_CAP
            self.state["rounds"].remove(rnd)
            self.log("round {}: not started, the cost cap (${:.2f}) is reached".format(r, self.args.max_cost))
            self._save()
            return

        round_dir = os.path.join(self.run_dir, "round_{}".format(r))
        os.makedirs(round_dir, exist_ok=True)
        task_text = self._round_task_text(r, round_dir)

        self._generate_round(r, rnd, round_dir, task_text)
        for cand in rnd["candidates"]:
            self._train_candidate(r, cand, round_dir)

        scored = [c for c in rnd["candidates"] if (c["score"] is not None)]
        if (self.screen):
            round_best = max(scored, key=lambda c: (c["score"], -c["k"])) if (len(scored) > 0) else None
        else:
            passed = [c for c in rnd["candidates"] if (c["gen_status"] == generate.STATUS_PASSED)]
            round_best = passed[0] if (len(passed) > 0) else None
        rnd["round_best"] = round_best["k"] if (round_best is not None) else None

        best = self.state["best"]
        if (round_best is not None and (best is None or (self.screen and round_best["score"] > best["score"]))):
            self.state["best"] = {"round": r, "k": round_best["k"], "code_file": round_best["code_file"],
                                  "code_hash": round_best["code_hash"], "score": round_best["score"],
                                  "run_dir": round_best["run_dir"]}
            self.log("round {}: new best is candidate {} ({})".format(r, round_best["k"], _fmt(round_best["score"])))
        else:
            self.log("round {}: the best so far stays {}".format(r, _best_label(best)))
        rnd["best_after"] = dict(self.state["best"]) if (self.state["best"] is not None) else None
        rnd["done"] = True
        self._save()
        return

    def _get_round(self, r):
        for rnd in self.state["rounds"]:
            if (rnd["round"] == r):
                return rnd
        rnd = {"round": r, "candidates": [_new_candidate(k) for k in range(1, self.args.candidates + 1)],
               "round_best": None, "best_after": None, "done": False}
        self.state["rounds"].append(rnd)
        self._save()
        return rnd

    def _round_task_text(self, r, round_dir):
        # the feedback is saved, so a resumed round sends the same prompt
        if (r == 1):
            return self.task_text
        path = os.path.join(round_dir, FEEDBACK_FILE)
        if (os.path.isfile(path)):
            with open(path, "r", encoding="utf-8") as f:
                feedback = f.read()
        else:
            feedback = self._build_feedback(r)
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(feedback)
        return self.task_text.rstrip() + "\n\n" + feedback

    def _build_feedback(self, r):
        prev = next(rnd for rnd in self.state["rounds"] if (rnd["round"] == r - 1))
        comparison = self._comparison_line(prev)
        if (self.mode == MODE_DESIGNER):
            summarize.check_designer_text(comparison, term_cols=[])

        best = self.state["best"]
        lines = ["## Feedback from earlier rounds", "", comparison, ""]
        if (best is None):
            lines += ["No module has trained successfully yet. Write a new module for the task."]
        else:
            with open(run_lib.abs_path(best["code_file"]), "r", encoding="utf-8") as f:
                src = f.read()
            summary = summarize.summarize_run(run_lib.abs_path(best["run_dir"]), task=self.args.task, mode=self.mode)
            lines += ["The best module so far (round {}, candidate {}) and its training summary:".format(
                          best["round"], best["k"]), "",
                      "```python", src.rstrip(), "```", "", summary, "",
                      "Write a new module that should score higher than the best so far."]
        return "\n".join(lines) + "\n"

    def _comparison_line(self, rnd):
        scores = [_fmt(c["score"]) for c in rnd["candidates"] if (c["score"] is not None)]
        failed = [c for c in rnd["candidates"] if (c["score"] is None)]
        reasons = sorted({_failure_reason(c) for c in failed})

        if (len(scores) > 0):
            line = "Round {}'s candidates scored {} ({} at the end of training)".format(
                rnd["round"], _join(scores), self.score_col)
            if (len(failed) > 0):
                line += ", and {} failed ({})".format(len(failed), ", ".join(reasons))
        else:
            line = "None of round {}'s {} candidates got a score ({})".format(
                rnd["round"], len(rnd["candidates"]), ", ".join(reasons))

        best = self.state["best"]
        if (best is None):
            line += "; there is no best module yet."
        else:
            line += "; the best so far scores {} (round {}, candidate {}).".format(
                _fmt(best["score"]), best["round"], best["k"])
        return line

    def _generate_round(self, r, rnd, round_dir, task_text):
        todo = [c for c in rnd["candidates"] if (c["gen_status"] is None)]
        if (len(todo) == 0):
            return
        success_file = run_lib.abs_path(self.state["step0"]["success_file"])
        gen_dir = lambda cand: os.path.join(round_dir, "cand_{}".format(cand["k"]), "gen")
        # made before any thread, so a missing credential stops the loop here; not needed when every
        # candidate's generation is already on disk
        new = [c for c in todo if (not os.path.isfile(os.path.join(gen_dir(c), RECORD_FILE)))]
        client = self._client() if (len(new) > 0) else None

        def job(cand):
            out_dir = gen_dir(cand)
            if (not os.path.isfile(os.path.join(out_dir, RECORD_FILE))):
                with self._lock:
                    if (self._spent() >= self.args.max_cost):
                        cand["gen_status"] = GEN_SKIPPED
                        self.state["stopped"] = STOPPED_COST_CAP
                        self._save()
                        return
            rec = self._load_or_generate(out_dir, lambda: generate.generate_until_pass(
                client, self.args.model, task_text, self.bank_file, out_dir, max_attempts=self.args.max_attempts,
                effort=self.args.effort, success_file=success_file))
            with self._lock:
                cand.update({"gen_status": rec["status"], "attempts": rec["attempts"], "cost": rec["cost"] or 0.0,
                             "code_file": run_lib.rel_path(rec["final_code_file"]) if rec["final_code_file"] else None,
                             "code_hash": rec["final_hash"]})
                if (rec["status"] != generate.STATUS_PASSED):
                    cand["train_status"] = TRAIN_NOT_TRAINED
                    cand["error"] = rec.get("error") or rec["status"]
                self._save()
                self.log("round {}, candidate {}: {} after {} attempt(s), ${:.4f} (total ${:.3f})".format(
                    r, cand["k"], rec["status"], rec["attempts"], rec["cost"] or 0.0, self._spent()))
            return

        workers = max(1, min(self.args.workers, len(todo)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(job, c) for c in todo]
            try:
                for fut in concurrent.futures.as_completed(futures):
                    fut.result()
            except BaseException:
                for fut in futures:
                    fut.cancel()
                raise

        if (self.state["stopped"] == STOPPED_COST_CAP):
            self.log("round {}: the cost cap (${:.2f}) was reached; no more candidates are generated".format(
                r, self.args.max_cost))
        return

    def _train_candidate(self, r, cand, round_dir):
        if (cand["gen_status"] != generate.STATUS_PASSED or cand["train_status"] is not None):
            return
        if (not self.screen):
            cand["train_status"] = TRAIN_NOT_SCREENED
            self._save()
            return

        cand_dir = os.path.join(round_dir, "cand_{}".format(cand["k"]))
        out_dir = os.path.join(cand_dir, "train")
        info = self._train(cand["code_file"], out_dir, cand_dir, self.args.screen_samples, self.args.rand_seed,
                           save_int_models=False, label="round {}, candidate {}".format(r, cand["k"]))
        status, values, error = self._check_run(info, cand["code_hash"], out_dir, [self.score_col])
        cand.update({"run_dir": run_lib.rel_path(out_dir), "returncode": info["returncode"],
                     "hashes_ok": status != TRAIN_HASH_MISMATCH, "train_status": status, "error": error,
                     "hours": info.get("hours"), "score": values.get(self.score_col) if (status == TRAIN_FINISHED) else None})
        self._save()
        self.log("round {}, candidate {}: {}, score {}".format(r, cand["k"], status, _fmt(cand["score"])))
        return

    def _train(self, code_file, out_dir, work_dir, samples, seed, save_int_models, label):
        # an earlier result on disk (finished or failed) is reused; a crash mid-run left none
        info = run_lib.read_run_info(out_dir)
        if (info is not None):
            self.log("{}: already trained ({})".format(label, info["status"]))
            return info
        self.log("{}: training {} for {:,} samples, seed {}".format(label, code_file, samples, seed))
        return run_lib.train_module(run_lib.abs_path(code_file), self.args.task, out_dir,
                                    os.path.join(work_dir, "env.yaml"), os.path.join(work_dir, "train_stdout.txt"),
                                    num_envs=self.args.num_envs, max_samples=samples, rand_seed=seed,
                                    save_int_models=save_int_models,
                                    success_code_file=run_lib.abs_path(self.state["step0"]["success_file"]))

    def _check_run(self, info, code_hash, out_dir, cols):
        # (status, {col: value}, error): finished only with matching hashes and finite values
        if (info["status"] != run_lib.STATUS_FINISHED):
            return TRAIN_FAILED, {}, info.get("error")
        success_hash = self.state["step0"]["success_hash"]
        if (code_hash not in info.get("saved_hashes", []) or info.get("success_hash") != success_hash
                or success_hash not in info.get("saved_success_hashes", [])):
            return TRAIN_HASH_MISMATCH, {}, "saved hashes {} / {} don't match {} / {}".format(
                info.get("saved_hashes"), info.get("saved_success_hashes"), code_hash, success_hash)
        final = run_lib.final_row(run_lib.read_log(out_dir)) or {}
        values = {c: final.get(c) for c in cols}
        if (not _finite(values.get(cols[0]))):
            return TRAIN_NO_SCORE, {}, "{} missing or not a number in the final log row".format(cols[0])
        return TRAIN_FINISHED, {c: (v if _finite(v) else None) for c, v in values.items()}, None

    #################### final run and results ####################

    def _final(self):
        final = self.state["final"]
        if (final is not None and final["status"] != FINAL_STARTED):
            return
        best = self.state["best"]
        if (best is None):
            self.state["final"] = {"status": FINAL_NO_BEST}
            self.log("final: no candidate passed, so there is no final run")
            self._save()
            return

        final_dir = os.path.join(self.run_dir, "final")
        out_dir = os.path.join(final_dir, "train")
        self.state["final"] = {"status": FINAL_STARTED, "run_dir": run_lib.rel_path(out_dir), "seed": self.args.final_seed,
                               "samples": self.args.final_samples, "code_file": best["code_file"],
                               "code_hash": best["code_hash"]}
        self._save()

        info = self._train(best["code_file"], out_dir, final_dir, self.args.final_samples, self.args.final_seed,
                           save_int_models=True, label="final")
        cols = [run_lib.LLM_SUCC_COL] + list(self.task["yardstick"])
        status, values, error = self._check_run(info, best["code_hash"], out_dir, cols)
        self.state["final"].update({"status": status, "returncode": info["returncode"], "error": error,
                                    "hours": info.get("hours"), "llm_succ_frac": values.get(run_lib.LLM_SUCC_COL),
                                    "yardstick": {c: values.get(c) for c in self.task["yardstick"]}})
        self._save()
        self.log("final: {}, {} {}".format(status, run_lib.LLM_SUCC_COL, _fmt(values.get(run_lib.LLM_SUCC_COL))))
        return

    def csv_columns(self):
        return (["date", "task", "run_name", "model", "feedback_mode", "rounds_run", "candidates", "screen_samples",
                 "final_samples", "rand_seed", "final_seed", "template_hash", "bank_hash", "success_hash",
                 "success_approval", "best_round", "best_k", "best_hash", "best_screen_score",
                 "final_" + run_lib.LLM_SUCC_COL] + list(self.task["yardstick"])
                + ["final_status", "gen_cost", "hours", "stopped"])

    def _write_csv(self):
        if (self.state["csv_written"]):
            return
        s0, best, final = self.state["step0"], self.state["best"], self.state["final"] or {}
        yardstick = final.get("yardstick") or {}
        hours = sum((c.get("hours") or 0.0) for rnd in self.state["rounds"] for c in rnd["candidates"])
        hours += final.get("hours") or 0.0
        row = {"date": _now(), "task": self.args.task, "run_name": self.args.run_name, "model": self.args.model,
               "feedback_mode": self.mode, "rounds_run": sum(1 for rnd in self.state["rounds"] if rnd.get("done")),
               "candidates": self.args.candidates, "screen_samples": self.args.screen_samples if self.screen else "",
               "final_samples": self.args.final_samples, "rand_seed": self.args.rand_seed,
               "final_seed": self.args.final_seed, "template_hash": self.hashes["template_hash"],
               "bank_hash": self.hashes["bank_hash"], "success_hash": s0["success_hash"],
               "success_approval": s0["status"],
               "best_round": best["round"] if best else "", "best_k": best["k"] if best else "",
               "best_hash": best["code_hash"] if best else "",
               "best_screen_score": _csv_num(best["score"]) if best else "",
               "final_" + run_lib.LLM_SUCC_COL: _csv_num(final.get("llm_succ_frac")),
               "final_status": final.get("status", ""), "gen_cost": "{:.4f}".format(self._spent()),
               "hours": "{:.3f}".format(hours), "stopped": self.state["stopped"] or ""}
        for c in self.task["yardstick"]:
            row[c] = _csv_num(yardstick.get(c))

        cols = self.csv_columns()
        exists = os.path.isfile(self.csv_file)
        if (exists):
            with open(self.csv_file, "r", encoding="utf-8", newline="") as f:
                header = next(csv.reader(f), None)
            if (header != cols):
                raise LoopError("{} has different columns; move it aside or use another output folder".format(
                    run_lib.rel_path(self.csv_file)))
        with open(self.csv_file, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            if (not exists):
                writer.writeheader()
            writer.writerow(row)
        self.state["csv_written"] = True
        self._save()
        self.log("results: appended a row to {}".format(run_lib.rel_path(self.csv_file)))
        return

    def _print_summary(self):
        best, final = self.state["best"], self.state["final"] or {}
        self.log("done: best {}; final {}; generation ${:.3f}{}".format(
            _best_label(best), final.get("status"), self._spent(),
            "; stopped at the cost cap" if (self.state["stopped"] == STOPPED_COST_CAP) else ""))
        return

    #################### helpers ####################

    def _load_or_generate(self, out_dir, generate_fn):
        # a finished generation leaves record.json, so a resumed loop never pays for it twice
        path = os.path.join(out_dir, RECORD_FILE)
        rec = _load_json(path)
        if (rec is None):
            rec = generate_fn()
            os.makedirs(out_dir, exist_ok=True)
            _write_json(path, rec)
        return rec


def _new_candidate(k):
    return {"k": k, "gen_status": None, "attempts": None, "cost": 0.0, "code_file": None, "code_hash": None,
            "train_status": None, "returncode": None, "hashes_ok": None, "score": None, "run_dir": None,
            "hours": None, "error": None}

def _failure_reason(cand):
    if (cand["gen_status"] == GEN_SKIPPED):
        return "skipped at the cost cap"
    if (cand["gen_status"] != generate.STATUS_PASSED):
        return "did not pass the execution check" if (cand["gen_status"] == generate.STATUS_FAILED) \
            else "generation {}".format(cand["gen_status"])
    return {TRAIN_FAILED: "training failed", TRAIN_HASH_MISMATCH: "the trained code didn't match",
            TRAIN_NO_SCORE: "no score in the log"}.get(cand["train_status"], str(cand["train_status"]))

def _best_label(best):
    if (best is None):
        return "none"
    return "round {}, candidate {} ({})".format(best["round"], best["k"], _fmt(best["score"]))

def _join(items):
    if (len(items) <= 2):
        return " and ".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]

def _fmt(v):
    return "{:.3f}".format(v) if _finite(v) else "n/a"

def _csv_num(v):
    return "{:.6g}".format(v) if _finite(v) else ""

def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def _file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:HASH_LEN]

def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")

def _load_json(path):
    if (not os.path.isfile(path)):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)
    return


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
