"""
Self-test for llm/runs.py. No GPU, no API, under a second. Run from anywhere:

    python tests/test_runs.py
"""

import hashlib
import math
import os
import sys
import tempfile
import unittest

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIMICKIT_DIR = os.path.join(REPO_DIR, "mimickit")
if (MIMICKIT_DIR not in sys.path):
    sys.path.insert(0, MIMICKIT_DIR)

import llm.runs as runs


def write_fake_log(path, header, rows):
    # the way util/logger.py writes: every column padded to 25, each row ended with "\r"
    template = "{:<25}" * len(header)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(template.format(*header) + "\r")
        for row in rows:
            f.write(template.format(*map(str, row)) + "\r")
    return


class ReadLogTest(unittest.TestCase):
    HEADER = ["Iteration", "Samples", "Rew_Pos", "Llm_Succ_Frac", "Loc_Succ_Rate"]
    ROWS = [[0, 655360, 0.11012285202741623, 0.0, 0.02],
            [50, 33423360, 0.4, float("nan"), 0.129],
            [100, 66191360, 0.5, 0.25, 0.315]]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        write_fake_log(os.path.join(self.dir, runs.LOG_FILE), self.HEADER, self.ROWS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_all_columns_as_floats(self):
        rows = runs.read_log(self.dir)
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(list(row.keys()), self.HEADER)
            for v in row.values():
                self.assertIsInstance(v, float)
        self.assertEqual(rows[0]["Rew_Pos"], 0.11012285202741623)
        self.assertTrue(math.isnan(rows[1]["Llm_Succ_Frac"]))

    def test_file_path_same_as_dir(self):
        self.assertEqual(runs.read_log(os.path.join(self.dir, runs.LOG_FILE))[2], runs.read_log(self.dir)[2])

    def test_final_row_and_series(self):
        rows = runs.read_log(self.dir)
        self.assertEqual(runs.final_row(rows)["Iteration"], 100.0)
        self.assertEqual(runs.final_row(rows)["Samples"], 66191360.0)
        self.assertEqual(runs.series(rows, "Loc_Succ_Rate"), [(0, 0.02), (50, 0.129), (100, 0.315)])
        self.assertEqual(runs.series(rows, "No_Such_Col"), [])
        self.assertIsNone(runs.final_row([]))

    def test_unparsable_value_is_nan(self):
        write_fake_log(os.path.join(self.dir, runs.LOG_FILE), ["Iteration", "Flag"], [[0, "True"]])
        self.assertTrue(math.isnan(runs.read_log(self.dir)[0]["Flag"]))

    def test_missing_and_header_only(self):
        self.assertEqual(runs.read_log(os.path.join(self.dir, "missing")), [])
        write_fake_log(os.path.join(self.dir, runs.LOG_FILE), self.HEADER, [])
        self.assertEqual(runs.read_log(self.dir), [])


class EnvConfigTest(unittest.TestCase):
    BASE = 'env_name: "task_location_llm"\n\nnum: 3 # keep\ntask_code_file: "old.py"\nllm_debug_compare: False\n'

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.tmp.name, "base.yaml")
        self.out = os.path.join(self.tmp.name, "sub", "out.yaml")

    def tearDown(self):
        self.tmp.cleanup()

    def _write_base(self, text):
        with open(self.base, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    def test_only_task_code_file_changes(self):
        self._write_base(self.BASE)
        runs.write_env_config("output\\x\\attempt_1.py", self.base, self.out)
        with open(self.out, "r", encoding="utf-8", newline="") as f:
            text = f.read()
        self.assertEqual(text, self.BASE.replace('"old.py"', "'output/x/attempt_1.py'"))

    def test_absolute_code_file_becomes_repo_relative(self):
        self._write_base(self.BASE)
        runs.write_env_config(os.path.join(runs.REPO_DIR, "output", "a.py"), self.base, self.out)
        with open(self.out, "r", encoding="utf-8") as f:
            self.assertIn("task_code_file: 'output/a.py'\n", f.read())

    def test_zero_or_two_lines_raise(self):
        for text in ["env_name: x\n", 'task_code_file: "a"\ntask_code_file: "b"\n']:
            self._write_base(text)
            with self.assertRaises(ValueError):
                runs.write_env_config("a.py", self.base, self.out)

    def test_success_file_inserted_after_task_code_file(self):
        self._write_base(self.BASE)
        runs.write_env_config("output/x/attempt_1.py", self.base, self.out, success_code_file="output/x/success.py")
        with open(self.out, "r", encoding="utf-8", newline="") as f:
            text = f.read()
        self.assertEqual(text, self.BASE.replace('task_code_file: "old.py"\n',
                                                 "task_code_file: 'output/x/attempt_1.py'\n"
                                                 "success_code_file: 'output/x/success.py'\n"))

    def test_success_file_replaces_existing_line(self):
        self._write_base(self.BASE + 'success_code_file: "old_success.py"\n')
        runs.write_env_config("a.py", self.base, self.out, success_code_file="output/s.py")
        with open(self.out, "r", encoding="utf-8") as f:
            text = f.read()
        self.assertEqual(text.count("success_code_file:"), 1)
        self.assertIn("success_code_file: 'output/s.py'\n", text)

    def test_no_success_file_leaves_base_line(self):
        self._write_base(self.BASE + "success_code_file: 'keep.py'\n")
        runs.write_env_config("a.py", self.base, self.out)
        with open(self.out, "r", encoding="utf-8") as f:
            self.assertIn("success_code_file: 'keep.py'\n", f.read())
        self._write_base(self.BASE)
        runs.write_env_config("a.py", self.base, self.out)
        with open(self.out, "r", encoding="utf-8") as f:
            self.assertNotIn("success_code_file", f.read())

    def test_paths_read_back_with_yaml(self):
        # backslashes are escapes inside double-quoted YAML, so Windows paths must not end up there
        import yaml
        cases = [
            ("output\\loop\\location\\run 1\\cand_0\\a.py", "output/loop/location/run 1/cand_0/a.py"),
            (os.path.join(runs.REPO_DIR, "output", "it's", "a.py"), "output/it's/a.py"),
            (os.path.join(runs.REPO_DIR, "output", 'say "hi"', "a.py"), 'output/say "hi"/a.py'),
            ("output/./x/../y\\new\\a.py", "output/y/new/a.py"),
        ]
        self._write_base(self.BASE)
        for given, expected in cases:
            runs.write_env_config(given, self.base, self.out, success_code_file=given.replace("a.py", "s.py"))
            with open(self.out, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            self.assertEqual(cfg["task_code_file"], expected, given)
            self.assertEqual(cfg["success_code_file"], expected.replace("a.py", "s.py"), given)
            self.assertEqual(cfg["num"], 3)

    def test_real_base_configs(self):
        for name, task in runs.TASKS.items():
            runs.write_env_config("output/x.py", task["env_config"], self.out)
            with open(self.out, "r", encoding="utf-8") as f:
                self.assertIn("task_code_file: 'output/x.py'", f.read(), name)


class TrainingProcessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = os.path.join(self.tmp.name, "logs", "run.txt")

    def tearDown(self):
        self.tmp.cleanup()

    def test_exit_code_and_output(self):
        code = runs.run_training([sys.executable, "-c", "import sys; print('hi'); sys.exit(3)"], self.log)
        self.assertEqual(code, 3)
        self.assertIn("hi", runs.tail_file(self.log))

    def test_missing_executable(self):
        code = runs.run_training([os.path.join(self.tmp.name, "no_such_program.exe")], self.log)
        self.assertEqual(code, -1)
        self.assertIn("could not start", runs.tail_file(self.log))

    def test_tail_splits_carriage_returns(self):
        path = os.path.join(self.tmp.name, "cr.txt")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("a\rb\r\nc\nd\r")
        self.assertEqual(runs.tail_file(path, n_lines=2), "c\nd")
        self.assertEqual(runs.tail_file(os.path.join(self.tmp.name, "missing.txt")), "")

    def test_train_cmd(self):
        out_dir = os.path.join(runs.REPO_DIR, "output", "x")
        cmd = runs.build_train_cmd("args/a.txt", os.path.join(runs.REPO_DIR, "output", "env.yaml"), out_dir,
                                   4096, 100000000, 1, python="python")
        self.assertEqual(cmd, ["python", "mimickit/run.py", "--mode", "train", "--arg_file", "args/a.txt",
                               "--env_config", "output/env.yaml", "--num_envs", "4096", "--visualize", "false",
                               "--max_samples", "100000000", "--logger", "tb", "--out_dir", "output/x",
                               "--rand_seed", "1", "--save_int_models", "true"])


class RunInfoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip_and_finished(self):
        self.assertIsNone(runs.read_run_info(self.dir))
        self.assertFalse(runs.is_run_finished(self.dir))

        info = {"status": runs.STATUS_FAILED, "returncode": 1, "error": "exit code 1\ntraceback"}
        runs.write_run_info(self.dir, info)
        self.assertEqual(runs.read_run_info(self.dir), info)
        self.assertFalse(runs.is_run_finished(self.dir))

        runs.write_run_info(self.dir, {"status": runs.STATUS_FINISHED, "returncode": 0})
        self.assertTrue(runs.is_run_finished(self.dir))
        self.assertEqual(os.listdir(self.dir), [runs.RUN_INFO_FILE])

    def test_corrupt_marker_is_not_finished(self):
        with open(os.path.join(self.dir, runs.RUN_INFO_FILE), "w", encoding="utf-8") as f:
            f.write('{"status": "fini')
        self.assertFalse(runs.is_run_finished(self.dir))

    def test_code_hashes(self):
        path = os.path.join(self.dir, "m.py")
        with open(path, "wb") as f:
            f.write(b"x = 1\n")
        self.assertEqual(runs.code_hash(path), hashlib.sha256(b"x = 1\n").hexdigest()[:12])
        for h in ["bbb", "aaa"]:
            open(os.path.join(self.dir, "task_code_{}.py".format(h)), "w").close()
        self.assertEqual(runs.saved_code_hashes(self.dir), ["aaa", "bbb"])
        self.assertEqual(runs.saved_code_hashes(os.path.join(self.dir, "missing")), [])

    def test_success_hashes(self):
        for h in ["bbb", "aaa"]:
            open(os.path.join(self.dir, "success_code_{}.py".format(h)), "w").close()
        open(os.path.join(self.dir, "task_code_ccc.py"), "w").close()
        self.assertEqual(runs.saved_success_hashes(self.dir), ["aaa", "bbb"])
        self.assertEqual(runs.saved_code_hashes(self.dir), ["ccc"])

    def test_train_module_records_success_hash(self):
        # a fake run.py: it writes the copies the env would save and a one-row log.txt
        code = os.path.join(self.dir, "cand.py")
        success = os.path.join(self.dir, "success.py")
        with open(code, "wb") as f:
            f.write(b"def compute_reward(state):\n    pass\n")
        with open(success, "wb") as f:
            f.write(b"def check_success(state):\n    pass\n")
        out_dir = os.path.join(self.dir, "run")
        env_file = os.path.join(self.dir, "env.yaml")

        def fake_run(cmd, log_file):
            for prefix, path in [("task_code_", code), ("success_code_", success)]:
                open(os.path.join(out_dir, prefix + runs.code_hash(path) + ".py"), "w").close()
            write_fake_log(os.path.join(out_dir, "log.txt"), ["Iteration", "Samples"], [[0, 655360]])
            open(log_file, "w").close()
            return 0

        real = runs.run_training
        runs.run_training = fake_run
        try:
            info = runs.train_module(code, "location", out_dir, env_file, os.path.join(self.dir, "train.txt"),
                                     num_envs=4, max_samples=1, rand_seed=1, success_code_file=success)
        finally:
            runs.run_training = real

        self.assertEqual(info["status"], runs.STATUS_FINISHED)
        self.assertEqual(info["success_hash"], runs.code_hash(success))
        self.assertEqual(info["saved_success_hashes"], [runs.code_hash(success)])
        self.assertEqual(info["saved_hashes"], [runs.code_hash(code)])
        self.assertEqual(runs.read_run_info(out_dir)["success_hash"], runs.code_hash(success))
        with open(env_file, "r", encoding="utf-8") as f:
            self.assertIn("success_code_file: '{}'".format(runs.rel_path(success)), f.read())

class RegistryTest(unittest.TestCase):
    def test_files_exist(self):
        for name, task in runs.TASKS.items():
            for key in ["env_config", "arg_file", "bank_file", "task_file"]:
                self.assertTrue(os.path.isfile(runs.abs_path(task[key])), "{} {}".format(name, key))
            self.assertIn(task["oracle_col"], task["yardstick"])

    def test_unknown_task(self):
        with self.assertRaises(KeyError):
            runs.get_task("jumping")


if __name__ == "__main__":
    unittest.main()
