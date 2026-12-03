"""
Tests for llm/summarize.py. No GPU, no API, under a second. Run from anywhere:

    python tests/test_summarize.py

The allowlist test is the important one. In designer mode the summary may show only the reward
terms (Rew_*), Llm_Succ_Frac, the task and style reward means, the episode length and the fall rate.
The test fails on any other column name or value, so a yardstick column added later can't slip in.
Oracle mode shows the yardstick on purpose, so the allowlist test doesn't apply to it.
"""

import json
import math
import os
import re
import sys
import tempfile
import unittest

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIMICKIT_DIR = os.path.join(REPO_DIR, "mimickit")
if (MIMICKIT_DIR not in sys.path):
    sys.path.insert(0, MIMICKIT_DIR)

import llm.runs as runs
import llm.summarize as summarize

# every column of a real location_v1 log.txt, plus one the code has never heard of
LOCATION_HEADER = [
    "Iteration", "Wall_Time", "Samples", "Samples_Per_Second", "Test_Return", "Test_Episode_Length",
    "Test_Episodes", "Train_Return", "Train_Episode_Length", "Train_Episodes", "Critic_Loss", "Actor_Loss",
    "Clip_Frac", "Imp_Ratio", "Action_Bound_Loss", "Adv_Mean", "Adv_Std", "Task_Reward_Mean",
    "Task_Reward_Std", "Style_Reward_Mean", "Style_Reward_Std", "Rew_Position", "Rew_Velocity",
    "Rew_Facing", "Llm_Succ_Frac", "Loc_Succ_Rate", "Loc_Final_Dist", "Loc_Segs_Counted", "Loc_Segs_Fell",
    "Loc_Segs_Excl_Near", "Loc_Segs_Excl_Time", "Loc_Eps", "Loc_Fall_Rate", "Obs_Norm_Mean",
    "Obs_Norm_Std", "Exp_Prob", "Future_Yardstick_Col"]
ITERS = [0, 50, 100, 150, 152]
TERMS = ["Rew_Position", "Rew_Velocity", "Rew_Facing"]

# the columns designer mode may show, and the column names the LLM may see
ALLOWED_VALUE_COLS = TERMS + ["Llm_Succ_Frac", "Task_Reward_Mean", "Style_Reward_Mean",
                              "Test_Episode_Length", "Loc_Fall_Rate"]
ALLOWED_NAMES = set(TERMS) | {"Llm_Succ_Frac"}
COL_TOKEN = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def write_log(path, header, rows):
    # the way util/logger.py writes: every column padded to 25, each row ended with "\r"
    template = "{:<25}" * len(header)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(template.format(*header) + "\r")
        for r in rows:
            f.write(template.format(*[r[h] for h in header]) + "\r")
    return

def sentinel_rows():
    """
    One row per iteration in ITERS. Allowed columns hold realistic values. Every other column holds
    a sentinel in [900, 1000), far from any allowed value, so a leak shows up as a number that
    shouldn't be there.
    """
    rows = []
    for k, it in enumerate(ITERS):
        r = {}
        for j, h in enumerate(LOCATION_HEADER):
            r[h] = 900.0 + j + 0.001 * (k + 1) + 0.0001 * j
        r["Iteration"] = it
        r["Samples"] = 655360 * (it + 1)
        r["Rew_Position"] = 0.11 + 0.05 * k
        r["Rew_Velocity"] = 0.21 + 0.06 * k
        r["Rew_Facing"] = 0.31 + 0.07 * k
        r["Llm_Succ_Frac"] = 0.041 + 0.03 * k
        r["Task_Reward_Mean"] = 0.151 + 0.04 * k
        r["Style_Reward_Mean"] = 1.231 + 0.05 * k
        r["Test_Episode_Length"] = 598.0 + 0.3 * k
        r["Loc_Fall_Rate"] = 0.0011 * (k + 1)
        rows.append(r)
    return rows

def make_rows(n=5, step=50, **cols):
    # rows for summarize_rows; each keyword is a column, given as a list of n values or one value
    rows = []
    for k in range(n):
        r = {"Iteration": float(k * step), "Samples": float(655360 * (k * step + 1))}
        for c, v in cols.items():
            r[c] = v[k] if isinstance(v, (list, tuple)) else v
        rows.append(r)
    return rows

def lin(a, b, n=5):
    return [a + (b - a) * k / max(n - 1, 1) for k in range(n)]

def clean_cols(n=5):
    return {"Rew_A": lin(0.2, 0.6, n), "Rew_B": lin(0.3, 0.7, n), "Llm_Succ_Frac": lin(0.05, 0.4, n),
            "Task_Reward_Mean": lin(0.2, 0.5, n), "Style_Reward_Mean": lin(1.2, 1.6, n),
            "Test_Episode_Length": 599.0, "Loc_Fall_Rate": 0.0}

def summarize_cols(n=5, max_ep_steps=600, **overrides):
    cols = clean_cols(n)
    cols.update(overrides)
    cols = {k: v for k, v in cols.items() if v is not None}
    return summarize.summarize_rows(make_rows(n, **cols), "location", max_ep_steps=max_ep_steps, control_freq=30)


class TestDesignerAllowlist(unittest.TestCase):
    def setUp(self):
        self.rows = sentinel_rows()
        self.text = summarize.summarize_rows(self.rows, "location", mode=summarize.MODE_DESIGNER,
                                             max_ep_steps=600, control_freq=30)

    def test_only_allowed_column_names(self):
        names = set(COL_TOKEN.findall(self.text))
        self.assertEqual(names - ALLOWED_NAMES, set(), self.text)

    def test_only_allowed_values(self):
        # every number in the text must come from an allowed column, the iterations, the sample
        # count, the episode limit, the [0, 1] range or a flag threshold; anything else fails
        ok = {"0", "1", "600", "20"}
        for r in self.rows:
            ok.add(str(int(r["Iteration"])))
            ok.add("{:.1f}".format(r["Samples"] / 1e6))
            for c in ALLOWED_VALUE_COLS:
                ok.add("{:.3f}".format(r[c]))
                ok.add("{:.1f}".format(r[c]))
        for name in dir(summarize):
            val = getattr(summarize, name)
            if (name.isupper() and isinstance(val, float)):
                ok.add("{:g}".format(val))
        found = set(NUMBER.findall(self.text))
        self.assertEqual(found - ok, set(), self.text)

    def test_no_sentinel_values(self):
        for r in self.rows:
            for c in LOCATION_HEADER:
                if (c in ALLOWED_VALUE_COLS or c in ("Iteration", "Samples")):
                    continue
                for s in ("{:.3f}".format(r[c]), "{:.1f}".format(r[c])):
                    self.assertNotIn(s, self.text, c)

    def test_fall_rate_only_under_plain_label(self):
        self.assertNotIn("Loc_Fall_Rate", self.text)
        self.assertNotIn("Fall_Rate", self.text)
        self.assertIn("fall rate (fraction of test episodes ending in a fall)", self.text)

    def test_check_designer_text_refuses_other_columns(self):
        summarize.check_designer_text("Rew_Position rose and Llm_Succ_Frac rose", TERMS)
        for bad in ("Loc_Succ_Rate is 0.5", "Future_Yardstick_Col 3", "Loc_Fall_Rate 0.1", "Rew_Other 0.2"):
            with self.assertRaises(ValueError, msg=bad):
                summarize.check_designer_text(bad, TERMS)

    def test_summarize_raises_if_a_name_leaks(self):
        # a designer summary that names a non-allowed column must not get through
        real = summarize.FALL_LABEL_LONG
        try:
            summarize.FALL_LABEL_LONG = "Loc_Fall_Rate"
            with self.assertRaises(ValueError):
                summarize.summarize_rows(self.rows, "location")
        finally:
            summarize.FALL_LABEL_LONG = real


class TestOracleMode(unittest.TestCase):
    # the yardstick is meant to appear here, so the allowlist test is skipped
    def test_yardstick_section(self):
        text = summarize.summarize_rows(sentinel_rows(), "location", mode=summarize.MODE_ORACLE)
        self.assertIn("Yardstick (oracle mode):", text)
        for c in runs.get_task("location")["yardstick"]:
            self.assertIn(c, text)

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            summarize.summarize_rows(sentinel_rows(), "location", mode="other")


class TestLayout(unittest.TestCase):
    def test_header_and_no_run_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = os.path.join(tmp, "claude-haiku-5-5_s00")
            os.makedirs(run_dir)
            write_log(os.path.join(run_dir, "log.txt"), LOCATION_HEADER, sentinel_rows())
            with open(os.path.join(run_dir, "run_info.json"), "w") as f:
                json.dump({"task": "location", "code_file": "output/model_compare/x/claude-haiku-5-5/s00/attempt_1.py"}, f)
            text = summarize.summarize_run(run_dir)
        self.assertTrue(text.startswith("Training summary for the current reward"), text)
        for s in ("claude", "haiku", "s00", "gpt", "attempt_1"):
            self.assertNotIn(s, text.lower())

    def test_start_middle_end(self):
        text = summarize.summarize_rows(sentinel_rows(), "location")
        self.assertIn("Start = 0, middle = 100, end = 152.", text)

    def test_line_count(self):
        n = len(summarize.summarize_rows(sentinel_rows(), "location", max_ep_steps=600, control_freq=30).splitlines())
        self.assertTrue(15 <= n <= 30, n)

    def test_success_series_capped(self):
        text = summarize_cols(n=20)
        line = [l for l in text.splitlines() if "@0," in l][0]
        pts = re.findall(r"@(\d+)", line)
        self.assertEqual(len(pts), summarize.MAX_SUCC_POINTS)
        self.assertEqual(pts[0], "0")
        self.assertEqual(pts[-1], str(19 * 50))

    def test_episode_limit_from_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "env_config.yaml"), "w") as f:
                f.write("env_name: x\nepisode_length: 20.0 # seconds\n")
            with open(os.path.join(tmp, "engine_config.yaml"), "w") as f:
                f.write('engine_name: "isaac_lab"\ncontrol_freq: 30\n')
            self.assertEqual(summarize.read_episode_limit(tmp), (600, 30.0))
            os.remove(os.path.join(tmp, "engine_config.yaml"))
            self.assertEqual(summarize.read_episode_limit(tmp), (None, None))

    def test_task_inferred_from_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_log(os.path.join(tmp, "log.txt"), LOCATION_HEADER, sentinel_rows())
            self.assertIn("Rew_Facing", summarize.summarize_run(tmp))
            header = [h for h in LOCATION_HEADER if h != "Loc_Fall_Rate"]
            write_log(os.path.join(tmp, "log.txt"), header, sentinel_rows())
            with self.assertRaises(ValueError):
                summarize.summarize_run(tmp)
            self.assertIn("Rew_Facing", summarize.summarize_run(tmp, task="location"))


class TestTrends(unittest.TestCase):
    def trend(self, vals, scale=1.0):
        return summarize._trend(list(range(0, 50 * len(vals), 50)), vals, scale)

    def test_trends(self):
        self.assertEqual(self.trend([0.1, 0.2, 0.3]), "rose")
        self.assertEqual(self.trend([0.5, 0.4, 0.3]), "fell")
        self.assertEqual(self.trend([0.30, 0.31, 0.31]), "flat")
        self.assertEqual(self.trend([0.1, 0.5, 0.1]), "peaked at iteration 50, then fell")
        self.assertEqual(self.trend([0.1]), "n/a")
        self.assertEqual(self.trend([math.nan, 0.1, 0.3]), "rose")

    def test_style_scale(self):
        # a 0.025 change is flat on a style reward around 1.5 (threshold 0.03), but not on a 0-1 term
        self.assertEqual(self.trend([1.500, 1.525], scale=1.5), "flat")
        self.assertEqual(self.trend([0.500, 0.525]), "rose")


class TestFlags(unittest.TestCase):
    def flags(self, text):
        return text.split("Flags:")[1]

    def test_clean_run(self):
        self.assertIn("Flags: none", summarize_cols())

    def test_already_high(self):
        text = summarize_cols(Rew_A=[0.95, 0.96, 0.97, 0.97, 0.98])
        self.assertIn("Rew_A is already >= 0.9 at the start, so it gives little learning signal.", self.flags(text))

    def test_too_hard(self):
        text = summarize_cols(Rew_B=[0.01, 0.02, 0.03, 0.02, 0.01])
        self.assertIn("Rew_B stays below 0.05 in every logged row", self.flags(text))

    def test_success_never(self):
        text = summarize_cols(Llm_Succ_Frac=0.005)
        self.assertIn("never rises above 0.01", self.flags(text))

    def test_success_loose(self):
        text = summarize_cols(Llm_Succ_Frac=lin(0.6, 0.8))
        self.assertIn("may be too loose", self.flags(text))

    def test_reward_and_success_disagree(self):
        text = summarize_cols(Llm_Succ_Frac=lin(0.05, 0.06))
        self.assertIn("The task reward rose (0.200 -> 0.500) but Llm_Succ_Frac stayed flat", self.flags(text))
        self.assertNotIn("stayed flat", self.flags(summarize_cols()))

    def test_success_fell(self):
        text = summarize_cols(Llm_Succ_Frac=[0.05, 0.2, 0.3, 0.2, 0.1])
        self.assertIn("Llm_Succ_Frac peaked at 0.300 at iteration 100, then fell to 0.100.", self.flags(text))

    def test_falls(self):
        text = summarize_cols(Loc_Fall_Rate=lin(0.0, 0.2), Test_Episode_Length=lin(599.0, 400.0))
        self.assertIn("The fall rate ends at 0.200", self.flags(text))
        self.assertIn("Test episodes end early (mean 400.0 of 600 steps)", self.flags(text))

    def test_style_drop(self):
        text = summarize_cols(Style_Reward_Mean=lin(1.6, 1.2))
        self.assertIn("The style reward fell from 1.600 to 1.200", self.flags(text))

    def test_data_problems(self):
        text = summarize_cols(Style_Reward_Mean=None, Loc_Fall_Rate=None)
        self.assertIn("Not in log.txt: style reward, fall rate.", self.flags(text))
        text = summarize_cols(Rew_A=[0.2, math.nan, 0.4, 0.5, 0.6])
        self.assertIn("not numbers: Rew_A.", self.flags(text))
        text = summarize_cols(Rew_A=None, Rew_B=None)
        self.assertIn("no reward-term columns", self.flags(text))


class TestEdgeCases(unittest.TestCase):
    def test_no_rows(self):
        text = summarize.summarize_rows([], "location")
        self.assertEqual(len(text.splitlines()), 1)
        self.assertIn("no logged rows", text)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("no logged rows", summarize.summarize_run(tmp, task="location"))

    def test_one_row(self):
        text = summarize_cols(n=1)
        self.assertIn("n/a", text)
        self.assertIn("Only one logged row", text)

    def test_two_rows(self):
        text = summarize_cols(n=2)
        self.assertIn("Start = 0, end = 50.", text)
        self.assertIn(" -", text)

    def test_no_episode_limit(self):
        text = summarize_cols(max_ep_steps=None)
        self.assertNotIn("of 600 steps", text)


class TestRealRuns(unittest.TestCase):
    # the location_v1 runs and the reference run, if they are on this machine
    RUN_DIRS = [os.path.join(REPO_DIR, "output", "model_compare", "location_v1", "train", d)
                for d in ("claude-haiku-5-5_s00", "claude-haiku-5-5_s01", "claude-sonnet-5-5_s00",
                          "claude-sonnet-5-5_s01", "gpt-6-luna_s00", "gpt-6-luna_s01",
                          "gpt-6.2-sol_s00", "gpt-6.2-sol_s01")] + \
               [runs.abs_path(runs.get_task("location")["ref_run_dir"])]

    def test_real_runs(self):
        found = [d for d in self.RUN_DIRS if os.path.isfile(os.path.join(d, "log.txt"))]
        if (len(found) == 0):
            self.skipTest("no location_v1 runs on this machine")
        for d in found:
            text = summarize.summarize_run(d, task="location")
            self.assertEqual(set(COL_TOKEN.findall(text)) - {"Llm_Succ_Frac"},
                             {t for t in COL_TOKEN.findall(text) if t.startswith("Rew_")}, d)
            self.assertNotIn(os.path.basename(d), text)
            self.assertTrue(15 <= len(text.splitlines()) <= 30, d)


if __name__ == "__main__":
    unittest.main()
