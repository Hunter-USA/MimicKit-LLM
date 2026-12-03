"""
Offline tests for llm/loop.py. Generation and training are replaced by fakes that write the same
files the real ones do (modules, record.json inputs, log.txt, the saved hash copies, run_info.json),
with scores scripted per (round, candidate). No GPU, no API, a few seconds.

    python tests/test_loop.py
"""

import csv
import io
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIMICKIT_DIR = os.path.join(REPO_DIR, "mimickit")
if (MIMICKIT_DIR not in sys.path):
    sys.path.insert(0, MIMICKIT_DIR)

import llm.generate as generate
import llm.loop as loop
import llm.runs as run_lib

SUCCESS_SRC = ('import torch\n\nSUCCESS_FN = "check_success"\n\n\ndef check_success(state):\n'
               '    dist = torch.norm(state["tar_pos"][..., 0:2] - state["root_pos"][..., 0:2], dim=-1)\n'
               '    return dist < 0.5\n')
LOG_HEADER = ["Iteration", "Samples", "Rew_Pos", "Rew_Vel", "Llm_Succ_Frac", "Task_Reward_Mean",
              "Style_Reward_Mean", "Test_Episode_Length", "Loc_Succ_Rate", "Loc_Final_Dist", "Loc_Fall_Rate"]
YARDSTICK_NAMES = ["Loc_Succ_Rate", "Loc_Final_Dist", "Loc_Fall_Rate", "Loc_"]


def path_key(path):
    # (round, candidate) from .../round_<r>/cand_<k>/..., or "final"
    m = re.search(r"round_(\d+)[\\/]cand_(\d+)", path)
    return (int(m.group(1)), int(m.group(2))) if m else "final"


class Fakes:
    """
    script: {(round, k) or "final": (Llm_Succ_Frac, Loc_Succ_Rate)}
    gen_fail / train_fail / mismatch / crash: sets of keys; crash raises once, like a reboot.
    """
    def __init__(self, script, gen_fail=(), train_fail=(), mismatch=(), crash=(), step0_fail=0, gen_cost=0.02):
        self.script = dict(script)
        self.gen_fail, self.train_fail, self.mismatch = set(gen_fail), set(train_fail), set(mismatch)
        self.crash = set(crash)
        self.step0_fail = step0_fail
        self.gen_cost = gen_cost
        self.step0_calls, self.gen_calls, self.train_calls = [], [], []
        return

    def install(self, test):
        real = (generate.generate_success_until_pass, generate.generate_until_pass, run_lib.train_module)
        generate.generate_success_until_pass = self.generate_success
        generate.generate_until_pass = self.generate
        run_lib.train_module = self.train
        def restore():
            generate.generate_success_until_pass, generate.generate_until_pass, run_lib.train_module = real
        test.addCleanup(restore)
        return self

    def _record(self, status, code_file, cost):
        return {"model": "claude-haiku-5-5", "status": status, "attempts": 1, "first_pass": status == "passed",
                "final_code_file": code_file, "final_hash": run_lib.code_hash(code_file) if code_file else None,
                "cost": cost, "usage": {}, "seconds": 0.1, "error": None, "attempt_records": []}

    def generate_success(self, client, model, task_text, bank_file, out_dir, max_attempts=5, effort="high"):
        self.step0_calls.append(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        if (len(self.step0_calls) <= self.step0_fail):
            return self._record("failed", None, 0.01)
        code_file = os.path.join(out_dir, "attempt_1.py")
        with open(code_file, "w", encoding="utf-8", newline="\n") as f:
            f.write(SUCCESS_SRC + "# try {}\n".format(len(self.step0_calls)))
        loop._write_json(os.path.join(out_dir, "attempt_1_check.json"),
                         {"ok": True, "stats": {"success_frac": 0.07, "success_frac_by_group": {"sim": 0.03, "target_at_root": 1.0}}})
        rec = self._record("passed", code_file, 0.01)
        rec["kind"] = "success"
        return rec

    def generate(self, client, model, task_text, bank_file, out_dir, max_attempts=5, effort="high", success_file=None):
        key = path_key(out_dir)
        self.gen_calls.append({"key": key, "task_text": task_text, "success_file": success_file})
        os.makedirs(out_dir, exist_ok=True)
        if (key in self.gen_fail):
            return self._record("failed", None, self.gen_cost)
        code_file = os.path.join(out_dir, "attempt_1.py")
        with open(code_file, "w", encoding="utf-8", newline="\n") as f:
            f.write("def compute_reward(state):\n    # module r{}k{}\n    return None\n".format(*key))
        return self._record("passed", code_file, self.gen_cost)

    def train(self, code_file, task, out_dir, env_file, log_file, num_envs, max_samples, rand_seed,
              save_int_models=True, success_code_file=None):
        key = path_key(out_dir)
        self.train_calls.append({"key": key, "samples": max_samples, "seed": rand_seed, "code_file": code_file,
                                 "success_code_file": success_code_file, "save_int_models": save_int_models})
        if (key in self.crash):
            self.crash.discard(key)
            raise RuntimeError("simulated crash while training {}".format(key))
        os.makedirs(out_dir, exist_ok=True)
        llm, loc = self.script[key]
        failed = key in self.train_fail
        if (not failed):
            rows = [[0, 655360, 0.1, 0.2, 0.01, 0.15, 1.2, 599.0, 0.0, 5.0, 0.0],
                    [50, max_samples, 0.4, 0.5, llm, 0.40, 1.6, 599.0, loc, 1.0, 0.0]]
            template = "{:<25}" * len(LOG_HEADER)
            with open(os.path.join(out_dir, "log.txt"), "w", encoding="utf-8", newline="") as f:
                f.write(template.format(*LOG_HEADER) + "\r")
                for r in rows:
                    f.write(template.format(*[str(v) for v in r]) + "\r")
        code_hash = run_lib.code_hash(code_file)
        success_hash = run_lib.code_hash(success_code_file)
        saved = "deadbeef0000" if (key in self.mismatch) else code_hash
        open(os.path.join(out_dir, "task_code_{}.py".format(saved)), "w").close()
        open(os.path.join(out_dir, "success_code_{}.py".format(success_hash)), "w").close()
        info = {"status": "failed" if failed else "finished", "returncode": 1 if failed else 0, "task": task,
                "code_file": run_lib.rel_path(code_file), "code_hash": code_hash,
                "saved_hashes": run_lib.saved_code_hashes(out_dir), "success_code_file": run_lib.rel_path(success_code_file),
                "success_hash": success_hash, "saved_success_hashes": run_lib.saved_success_hashes(out_dir),
                "samples": max_samples, "hours": 0.5, "error": "exit code 1\nboom" if failed else None}
        run_lib.write_run_info(out_dir, info)
        return info


SCRIPT = {(1, 1): (0.10, 0.50), (1, 2): (0.20, 0.10), (2, 1): (0.15, 0.90), (2, 2): (0.30, 0.20), "final": (0.40, 0.60)}


class LoopTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.lines = []

    def args(self, *extra):
        base = ["--task", "location", "--model", "claude-haiku-5-5", "--run_name", "t", "--rounds", "2",
                "--candidates", "2", "--screen_samples", "1000", "--final_samples", "5000", "--rand_seed", "1001",
                "--final_seed", "1", "--out_root", self.root]
        return loop.parse_args(base + list(extra))

    def run_loop(self, *extra, approve="a"):
        approve_fn = (lambda pending: approve) if isinstance(approve, str) else approve
        lp = loop.Loop(self.args(*extra), clients={"anthropic": object()}, approve_fn=approve_fn,
                       log_fn=self.lines.append)
        with redirect_stdout(io.StringIO()):
            return lp.run(), lp

    def csv_rows(self):
        path = os.path.join(self.root, "location", loop.RESULTS_FILE)
        if (not os.path.isfile(path)):
            return []
        with open(path, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def round2_prompt(self, fakes):
        return next(c["task_text"] for c in fakes.gen_calls if c["key"] == (2, 1))


class DesignerTest(LoopTest):
    def test_two_rounds(self):
        fakes = Fakes(SCRIPT).install(self)
        state, lp = self.run_loop()

        self.assertEqual(state["rounds"][0]["best_after"]["k"], 2)
        self.assertEqual((state["best"]["round"], state["best"]["k"], state["best"]["score"]), (2, 2, 0.30))

        prompt = self.round2_prompt(fakes)
        self.assertIn("# module r1k2", prompt)                                  # the best module's code
        self.assertIn("Training summary for the current reward", prompt)
        self.assertIn("Round 1's candidates scored 0.100 and 0.200 (Llm_Succ_Frac at the end of training); "
                      "the best so far scores 0.200 (round 1, candidate 2).", prompt)
        feedback = prompt[prompt.index("## Feedback from earlier rounds"):]
        for name in YARDSTICK_NAMES:
            self.assertNotIn(name, feedback)
        with open(os.path.join(lp.run_dir, "round_2", loop.FEEDBACK_FILE), "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), feedback)

        success_file = run_lib.abs_path(state["step0"]["success_file"])
        self.assertTrue(all(c["success_file"] == success_file for c in fakes.gen_calls))
        self.assertTrue(all(t["success_code_file"] == success_file for t in fakes.train_calls))

        final = fakes.train_calls[-1]
        self.assertEqual((final["key"], final["samples"], final["seed"], final["save_int_models"]), ("final", 5000, 1, True))
        self.assertTrue(all(t["seed"] == 1001 and t["samples"] == 1000 for t in fakes.train_calls[:-1]))

        rows = self.csv_rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(list(row.keys()), lp.csv_columns())
        self.assertEqual((row["best_round"], row["best_k"], row["best_screen_score"]), ("2", "2", "0.3"))
        self.assertEqual((row["final_Llm_Succ_Frac"], row["Loc_Succ_Rate"], row["final_status"]), ("0.4", "0.6", "finished"))
        self.assertEqual(row["success_hash"], state["step0"]["success_hash"])
        self.assertEqual(row["template_hash"], loop._file_hash(generate.TEMPLATE_FILE))
        self.assertEqual(row["bank_hash"], loop._file_hash(run_lib.abs_path(run_lib.TASKS["location"]["bank_file"])))
        self.assertEqual((row["rounds_run"], row["stopped"], row["gen_cost"]), ("2", "", "0.0900"))

    def test_ties(self):
        script = dict(SCRIPT)
        script[(1, 1)] = (0.20, 0.5)          # tie within round 1: the lower k wins
        script[(2, 1)] = (0.20, 0.5)          # equal to the best: no replacement
        script[(2, 2)] = (0.10, 0.5)
        Fakes(script).install(self)
        state, _ = self.run_loop()
        self.assertEqual((state["best"]["round"], state["best"]["k"]), (1, 1))


class OracleTest(LoopTest):
    def test_oracle_scores_by_yardstick(self):
        fakes = Fakes(SCRIPT).install(self)
        state, _ = self.run_loop("--feedback_mode", "oracle")
        # Llm_Succ_Frac would pick (2, 2); the yardstick picks (2, 1)
        self.assertEqual((state["best"]["round"], state["best"]["k"], state["best"]["score"]), (2, 1, 0.90))
        prompt = self.round2_prompt(fakes)
        self.assertIn("(Loc_Succ_Rate at the end of training)", prompt)
        self.assertIn("Yardstick (oracle mode):", prompt)
        self.assertIn("# module r1k1", prompt)


class ResumeTest(LoopTest):
    def test_crash_and_rerun(self):
        fakes = Fakes(SCRIPT, crash={(2, 1)}).install(self)
        with self.assertRaises(RuntimeError):
            self.run_loop()
        state, _ = self.run_loop()
        self.assertEqual(state["final"]["status"], "finished")
        self.assertEqual(len(fakes.step0_calls), 1)
        self.assertEqual(sorted(c["key"] for c in fakes.gen_calls), [(1, 1), (1, 2), (2, 1), (2, 2)])
        trained = [t["key"] for t in fakes.train_calls]
        self.assertEqual(trained.count((1, 1)), 1)
        self.assertEqual(trained.count((2, 1)), 2)            # the crashed run starts over
        self.assertEqual(len(self.csv_rows()), 1)

        n_gen, n_train = len(fakes.gen_calls), len(fakes.train_calls)
        self.run_loop()                                       # a finished loop: nothing to do
        self.assertEqual((len(fakes.gen_calls), len(fakes.train_calls), len(self.csv_rows())), (n_gen, n_train, 1))

    def test_resume_needs_no_client(self):
        # killed after both record.json files were written but before state.json recorded them: the rerun
        # reads the records, generates nothing, and so needs no API client
        fakes = Fakes(SCRIPT, crash={(1, 1)}).install(self)
        with self.assertRaises(RuntimeError):
            self.run_loop("--rounds", "1")
        state_file = os.path.join(self.root, "location", "t", loop.STATE_FILE)
        state = loop._load_json(state_file)
        for cand in state["rounds"][0]["candidates"]:
            cand.update(loop._new_candidate(cand["k"]))
        loop._write_json(state_file, state)
        lp = loop.Loop(self.args("--rounds", "1"), clients={}, approve_fn=lambda p: "a", log_fn=self.lines.append)
        lp._client = lambda: self.fail("the resumed round asked for an API client")
        with redirect_stdout(io.StringIO()):
            state = lp.run()
        self.assertEqual(state["final"]["status"], "finished")
        self.assertEqual(len(fakes.gen_calls), 2)

    def test_more_rounds_before_the_final_run(self):
        script = dict(SCRIPT)
        script.update({(3, 1): (0.5, 0.5), (3, 2): (0.1, 0.1)})
        fakes = Fakes(script, crash={(1, 2)}).install(self)
        with self.assertRaises(RuntimeError):
            self.run_loop("--rounds", "1")
        state, _ = self.run_loop("--rounds", "3")
        self.assertEqual(len(state["rounds"]), 3)
        self.assertEqual((state["best"]["round"], state["best"]["k"]), (3, 1))

    def test_more_rounds_after_the_final_run(self):
        Fakes(SCRIPT).install(self)
        self.run_loop()
        with self.assertRaises(loop.LoopError) as cm:
            self.run_loop("--rounds", "3")
        self.assertIn("final run has started", str(cm.exception))
        self.assertEqual(len(self.csv_rows()), 1)

    def test_changed_input(self):
        Fakes(SCRIPT).install(self)
        self.run_loop()
        with self.assertRaises(loop.LoopError) as cm:
            lp = loop.Loop(loop.parse_args(["--task", "location", "--model", "gpt-6-luna", "--run_name", "t",
                                            "--rounds", "2", "--candidates", "2", "--out_root", self.root]),
                           clients={}, approve_fn=lambda p: "a")
            with redirect_stdout(io.StringIO()):
                lp.run()
        self.assertIn("model", str(cm.exception))


class ShortcutAndSeedTest(LoopTest):
    def test_zero_shot(self):
        fakes = Fakes(SCRIPT).install(self)
        state, _ = self.run_loop("--rounds", "1", "--candidates", "1", "--final_seed", "1001")
        self.assertEqual([t["key"] for t in fakes.train_calls], ["final"])
        self.assertFalse(state["screened"])
        self.assertEqual(state["rounds"][0]["candidates"][0]["train_status"], loop.TRAIN_NOT_SCREENED)
        row = self.csv_rows()[0]
        self.assertEqual((row["best_screen_score"], row["screen_samples"], row["final_Llm_Succ_Frac"]), ("", "", "0.4"))
        self.assertFalse(any("repeats the screening seed" in l for l in self.lines))
        with self.assertRaises(loop.LoopError):
            self.run_loop("--rounds", "2", "--candidates", "1", "--final_seed", "1001")

    def test_seed_warning(self):
        Fakes(SCRIPT).install(self)
        self.run_loop("--final_seed", "1001")
        self.assertTrue(any("repeats the screening seed" in l for l in self.lines))

    def test_no_seed_warning_with_the_convention(self):
        Fakes(SCRIPT).install(self)
        self.run_loop()
        self.assertFalse(any("repeats the screening seed" in l for l in self.lines))


class FailureTest(LoopTest):
    def test_failures_are_recorded(self):
        fakes = Fakes(SCRIPT, gen_fail={(1, 1)}, train_fail={(1, 2)}, mismatch={(2, 1)}).install(self)
        state, _ = self.run_loop()
        r1, r2 = state["rounds"][0]["candidates"], state["rounds"][1]["candidates"]
        self.assertEqual((r1[0]["gen_status"], r1[0]["train_status"]), ("failed", loop.TRAIN_NOT_TRAINED))
        self.assertEqual(r1[1]["train_status"], loop.TRAIN_FAILED)
        self.assertEqual(r2[0]["train_status"], loop.TRAIN_HASH_MISMATCH)
        self.assertIsNone(r2[0]["score"])
        self.assertEqual((state["best"]["round"], state["best"]["k"]), (2, 2))

        prompt = self.round2_prompt(fakes)
        self.assertIn("None of round 1's 2 candidates got a score (did not pass the execution check, training failed); "
                      "there is no best module yet.", prompt)
        self.assertIn("No module has trained successfully yet.", prompt)
        self.assertNotIn("```python", prompt)

    def test_nothing_passes(self):
        fakes = Fakes(SCRIPT, gen_fail={(1, 1), (1, 2), (2, 1), (2, 2)}).install(self)
        state, _ = self.run_loop()
        self.assertEqual(state["final"]["status"], loop.FINAL_NO_BEST)
        self.assertEqual(fakes.train_calls, [])
        row = self.csv_rows()[0]
        self.assertEqual((row["final_status"], row["best_hash"], row["final_Llm_Succ_Frac"], row["Loc_Succ_Rate"]),
                         ("no_best", "", "", ""))

    def test_cost_cap(self):
        fakes = Fakes(SCRIPT, gen_cost=0.02).install(self)
        state, _ = self.run_loop("--max_cost", "0.05")      # 0.01 step 0 + 2 x 0.02 in round 1
        self.assertEqual(state["stopped"], loop.STOPPED_COST_CAP)
        self.assertEqual(len(state["rounds"]), 1)
        self.assertEqual(sorted(c["key"] for c in fakes.gen_calls), [(1, 1), (1, 2)])
        self.assertEqual(state["final"]["status"], "finished")
        self.assertEqual(self.csv_rows()[0]["stopped"], loop.STOPPED_COST_CAP)


class ApprovalTest(LoopTest):
    def test_regenerate_then_approve(self):
        answers = iter(["r", "a"])
        fakes = Fakes(SCRIPT).install(self)
        state, lp = self.run_loop(approve=lambda pending: next(answers))
        self.assertEqual(len(fakes.step0_calls), 2)
        self.assertEqual(state["step0"]["status"], loop.S0_APPROVED)
        self.assertEqual(state["step0"]["tries"], 2)
        with open(os.path.join(lp.run_dir, "success", loop.SUCCESS_FILE), "r", encoding="utf-8") as f:
            self.assertIn("# try 2", f.read())
        self.assertTrue(any("target_at_root" in l and "1.000" in l for l in self.lines))   # shown to the designer

    def test_auto_accept(self):
        Fakes(SCRIPT).install(self)
        lp = loop.Loop(self.args("--auto_approve"), clients={"anthropic": object()}, log_fn=self.lines.append)
        with redirect_stdout(io.StringIO()):
            state = lp.run()
        self.assertEqual(state["step0"]["status"], loop.S0_AUTO)
        self.assertTrue(any("auto-accepted without review" in l for l in self.lines))
        self.assertEqual(self.csv_rows()[0]["success_approval"], loop.S0_AUTO)

    def test_reject_every_try(self):
        fakes = Fakes(SCRIPT).install(self)
        with self.assertRaises(loop.LoopError):
            self.run_loop("--max_step0_tries", "2", approve="r")
        self.assertEqual(len(fakes.step0_calls), 2)
        self.assertEqual(fakes.gen_calls, [])

    def test_quit_then_resume_asks_again(self):
        fakes = Fakes(SCRIPT).install(self)
        with self.assertRaises(loop.LoopQuit):
            self.run_loop(approve="q")
        state, _ = self.run_loop(approve="a")
        self.assertEqual(len(fakes.step0_calls), 1)           # the same check, not a new one
        self.assertEqual(state["step0"]["status"], loop.S0_APPROVED)

    def test_failed_try_counts(self):
        fakes = Fakes(SCRIPT, step0_fail=1).install(self)
        state, _ = self.run_loop()
        self.assertEqual((len(fakes.step0_calls), state["step0"]["tries"]), (2, 2))


class CsvTest(LoopTest):
    def test_header_mismatch_raises(self):
        os.makedirs(os.path.join(self.root, "location"))
        with open(os.path.join(self.root, "location", loop.RESULTS_FILE), "w", encoding="utf-8") as f:
            f.write("date,task\n")
        Fakes(SCRIPT).install(self)
        with self.assertRaises(loop.LoopError):
            self.run_loop()


if __name__ == "__main__":
    unittest.main()
