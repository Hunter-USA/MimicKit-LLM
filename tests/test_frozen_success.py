"""
Tests for the frozen success check: util/generated_task.py's SuccessCheck and success_path, the
success-only and paired modes of llm/exec_check.py, and generation with a fixed check in
llm/generate.py. CPU torch, no GPU, no network. The exec checks run real worker processes, so this
takes about a minute.

    python tests/test_frozen_success.py
"""

import json
import os
import sys
import tempfile
import unittest

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIMICKIT_DIR = os.path.join(REPO_DIR, "mimickit")
for path in (MIMICKIT_DIR, os.path.dirname(os.path.abspath(__file__))):
    if (path not in sys.path):
        sys.path.insert(0, path)

import torch

import llm.exec_check as exec_check
import llm.generate as generate
import util.generated_task as generated_task
import util.task_state as task_state
from test_providers import BANK_FILE, GOOD_CODE, FakeAnthropic, FakeOpenAI, fenced, openai_response

DEVICE = "cpu"

SUCCESS_HEAD = "import torch\n\nSUCCESS_FN = \"check_success\"\n\n"

def success_module(body):
    return SUCCESS_HEAD + "def check_success(state):\n    dist = torch.norm(state[\"tar_pos\"][..., 0:2] - state[\"root_pos\"][..., 0:2], dim=-1)\n" + body

GOOD_SUCCESS = success_module("    return dist < 0.5\n")
FLOAT_SUCCESS = success_module("    return (dist < 0.5).float()\n")
ALWAYS_SUCCESS = success_module("    return dist >= 0.0\n")
BATCH_SUCCESS = success_module("    return dist <= dist.min()\n")      # depends on the rest of the batch
SYNTAX_SUCCESS = SUCCESS_HEAD + "def check_success(state)\n    return None\n"
MISSING_SUCCESS = SUCCESS_HEAD + "def is_done(state):\n    return None\n"
STRICT_SUCCESS = success_module("    return dist < 0.1\n")               # differs from the module's own

REWARD_ONLY = GOOD_CODE[:GOOD_CODE.index("def check_success")].rstrip() + "\n"
BROKEN_OWN = REWARD_ONLY + "\n\ndef check_success(state):\n    raise RuntimeError(\"never called\")\n"


def write(dir_name, name, text):
    path = os.path.join(dir_name, name)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path

def bank_state(n=64):
    bank = torch.load(BANK_FILE, map_location="cpu")
    ids = torch.arange(n)
    raw = {k: (v[ids] if torch.is_tensor(v) else v) for k, v in bank["raw"].items()}
    # include target-at-root rows so some states succeed
    start = bank["groups"]["target_at_root"][0]
    for k, v in bank["raw"].items():
        if (torch.is_tensor(v)):
            raw[k] = torch.cat([raw[k], v[start:start + 8]])
    return task_state.assemble_task_state(raw)


class LogCapture:
    # records Logger.print while active
    def __enter__(self):
        self.lines = []
        self._real = generated_task.Logger.print
        generated_task.Logger.print = staticmethod(lambda *a, **k: self.lines.append(" ".join(str(x) for x in a)))
        return self

    def __exit__(self, *exc):
        generated_task.Logger.print = self._real
        return False


class TmpTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()


class SuccessCheckTest(TmpTest):
    def test_load_hash_check_save(self):
        path = write(self.dir, "success.py", GOOD_SUCCESS)
        with LogCapture() as log:
            check = generated_task.SuccessCheck(path)
        self.assertEqual(check.get_hash(), exec_check._file_hash(path))
        self.assertTrue(any("Loaded success check" in l and check.get_hash() in l for l in log.lines), log.lines)

        state = bank_state()
        success = check.check(state)
        self.assertEqual(success.dtype, torch.bool)
        self.assertTrue(bool(success.any()) and not bool(success.all()))

        out_dir = os.path.join(self.dir, "run")
        os.makedirs(out_dir)
        saved = check.save_source(out_dir)
        self.assertEqual(os.path.basename(saved), "success_code_{}.py".format(check.get_hash()))
        with open(saved, "rb") as f, open(path, "rb") as g:
            self.assertEqual(f.read(), g.read())

    def test_float_result_rejected(self):
        check = generated_task.SuccessCheck(write(self.dir, "success.py", FLOAT_SUCCESS))
        with self.assertRaises(ValueError) as cm:
            check.check(bank_state())
        self.assertIn("success.py", str(cm.exception))


class GeneratedTaskTest(TmpTest):
    def test_reward_only_module_needs_success_path(self):
        code = write(self.dir, "cand.py", REWARD_ONLY)
        success = write(self.dir, "success.py", GOOD_SUCCESS)
        with self.assertRaises(ValueError):
            generated_task.GeneratedTask(code)
        gen = generated_task.GeneratedTask(code, success_path=success)
        gen.init_terms(bank_state())
        self.assertEqual(gen.get_success_hash(), exec_check._file_hash(success))
        self.assertEqual(gen.check_success(bank_state()).dtype, torch.bool)

    def test_own_check_is_ignored_with_a_note(self):
        code = write(self.dir, "cand.py", BROKEN_OWN)
        success = write(self.dir, "success.py", GOOD_SUCCESS)
        with LogCapture() as log:
            gen = generated_task.GeneratedTask(code, success_path=success)
        self.assertTrue(any(l.startswith("Note: ") and "ignored" in l for l in log.lines), log.lines)
        gen.init_terms(bank_state())
        gen.check_success(bank_state())   # the module's own would raise

    def test_frozen_function_is_used(self):
        state = bank_state()
        code = write(self.dir, "cand.py", GOOD_CODE)
        strict = write(self.dir, "strict.py", STRICT_SUCCESS)
        own = generated_task.GeneratedTask(code).check_success(state)
        frozen = generated_task.GeneratedTask(code, success_path=strict).check_success(state)
        expected = generated_task.SuccessCheck(strict).check(state)
        self.assertTrue(torch.equal(frozen, expected))
        self.assertFalse(torch.equal(own, frozen))

    def test_both_sources_saved(self):
        code = write(self.dir, "cand.py", REWARD_ONLY)
        success = write(self.dir, "success.py", GOOD_SUCCESS)
        gen = generated_task.GeneratedTask(code, success_path=success)
        out_dir = os.path.join(self.dir, "run")
        os.makedirs(out_dir)
        gen.save_source(out_dir)
        self.assertEqual(sorted(os.listdir(out_dir)), sorted(["task_code_{}.py".format(gen.get_hash()),
                                                              "success_code_{}.py".format(gen.get_success_hash())]))

    def test_no_success_path_unchanged(self):
        gen = generated_task.GeneratedTask(write(self.dir, "cand.py", GOOD_CODE))
        self.assertIsNone(gen.get_success_hash())
        self.assertIsNone(gen.get_success_path())


class SuccessOnlyCheckTest(TmpTest):
    def run_check(self, text):
        return exec_check.run_success_check(write(self.dir, "success.py", text), BANK_FILE, device=DEVICE)

    def test_good_passes(self):
        r = self.run_check(GOOD_SUCCESS)
        self.assertTrue(r["ok"], r["message"])
        self.assertIsNone(r["code_file"])
        self.assertEqual(r["success_hash"], exec_check._file_hash(r["success_file"]))
        self.assertIn("success_frac_by_group", r["stats"])
        self.assertNotIn("terms", r["stats"])

    def test_failures(self):
        cases = [(FLOAT_SUCCESS, "success"), (ALWAYS_SUCCESS, "success_not_always"),
                 (BATCH_SUCCESS, "batch_size"), (SYNTAX_SUCCESS, "success_load"), (MISSING_SUCCESS, "success_load")]
        for text, check in cases:
            r = self.run_check(text)
            self.assertFalse(r["ok"], check)
            self.assertEqual(r["check"], check, r["message"])
            self.assertNotIn(self.dir, r["message"])


class PairedCheckTest(TmpTest):
    def test_reward_only_and_broken_own_pass(self):
        success = write(self.dir, "success.py", GOOD_SUCCESS)
        for name, text in [("reward_only.py", REWARD_ONLY), ("broken_own.py", BROKEN_OWN)]:
            r = exec_check.run_exec_check(write(self.dir, name, text), BANK_FILE, device=DEVICE, success_file=success)
            self.assertTrue(r["ok"], (name, r["message"]))
            self.assertEqual(r["success_hash"], exec_check._file_hash(success))
            self.assertIn("terms", r["stats"])

    def test_reward_only_fails_alone(self):
        r = exec_check.run_exec_check(write(self.dir, "cand.py", REWARD_ONLY), BANK_FILE, device=DEVICE)
        self.assertEqual(r["check"], "load")

    def test_bad_frozen_file_is_setup(self):
        code = write(self.dir, "cand.py", REWARD_ONLY)
        r = exec_check.run_exec_check(code, BANK_FILE, device=DEVICE, success_file=os.path.join(self.dir, "missing.py"))
        self.assertEqual(r["check"], exec_check.SETUP_CHECK)
        r = exec_check.run_exec_check(code, BANK_FILE, device=DEVICE,
                                      success_file=write(self.dir, "bad.py", SYNTAX_SUCCESS))
        self.assertEqual(r["check"], exec_check.SETUP_CHECK)

    def test_paired_load_description(self):
        bad = REWARD_ONLY.replace("def compute_reward", "def compute_rewards")
        r = exec_check.run_exec_check(write(self.dir, "cand.py", bad), BANK_FILE, device=DEVICE,
                                      success_file=write(self.dir, "success.py", GOOD_SUCCESS))
        self.assertEqual(r["check"], "load")
        self.assertIn("loading the module and finding compute_reward.", r["message"])


class GenerateTest(TmpTest):
    def test_fixed_success_check(self):
        success = write(self.dir, "success.py", GOOD_SUCCESS)
        out = os.path.join(self.dir, "s00")
        client = FakeAnthropic([(fenced(REWARD_ONLY), "end_turn")])
        rec = generate.generate_until_pass(client, "claude-haiku-5-5", "Task: Location", BANK_FILE, out,
                                           success_file=success)
        self.assertEqual(rec["status"], generate.STATUS_PASSED, rec["attempt_records"])
        self.assertEqual(rec["success_hash"], exec_check._file_hash(success))

        call = client.calls[0]
        self.assertEqual(call["system"], generate.FIXED_SUCCESS_SYSTEM_PROMPT)
        first = call["messages"][0]["content"]
        self.assertIn("Fixed success check", first)
        self.assertIn(GOOD_SUCCESS.strip(), first)
        self.assertLess(first.index("Fixed success check"), first.index("Task: Location"))

        with open(os.path.join(out, "attempt_1_check.json"), "r", encoding="utf-8") as f:
            self.assertEqual(json.load(f)["success_hash"], rec["success_hash"])
        with open(os.path.join(out, "transcript.json"), "r", encoding="utf-8") as f:
            self.assertEqual(json.load(f)["success_hash"], rec["success_hash"])

    def test_step0_fixes_a_broken_check(self):
        out = os.path.join(self.dir, "success")
        client = FakeOpenAI([openai_response(text=fenced(ALWAYS_SUCCESS), n=1),
                             openai_response(text=fenced(GOOD_SUCCESS), n=2)])
        rec = generate.generate_success_until_pass(client, "gpt-6-luna", "Task: Location", BANK_FILE, out)
        self.assertEqual(rec["status"], generate.STATUS_PASSED)
        self.assertEqual(rec["kind"], "success")
        self.assertEqual([a["check"] for a in rec["attempt_records"]], ["success_not_always", None])

        first = client.calls[0]
        self.assertEqual(first["instructions"], generate.SUCCESS_SYSTEM_PROMPT)
        self.assertTrue(first["input"][0]["content"].endswith(generate.SUCCESS_REQUEST))
        retry = client.calls[1]["input"][-1]["content"]
        self.assertIn("success_not_always", retry)
        self.assertTrue(retry.endswith(generate.FIX_REQUEST))

    def test_extract_prefers_the_requested_function(self):
        text = fenced(REWARD_ONLY) + fenced(GOOD_SUCCESS) + fenced("x = 1\n")
        self.assertIn("def check_success", generate.extract_code(text, generate.REQUIRE_SUCCESS))
        self.assertIn("def compute_reward", generate.extract_code(text, generate.REQUIRE_REWARD))
        self.assertEqual(generate.extract_code(text), "x = 1\n")   # no block has both: the last one


if __name__ == "__main__":
    unittest.main()
