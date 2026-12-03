"""
Offline tests for llm/providers.py and the provider-independent retry loop in llm/generate.py.
Fake clients stand in for both APIs, so this needs no network and no credentials. The retry tests
run the real execution check on the location state bank, so they take a few seconds.

    python tests/test_providers.py
"""

import json
import math
import os
import sys
import tempfile
import types
import unittest

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIMICKIT_DIR = os.path.join(REPO_DIR, "mimickit")
if (MIMICKIT_DIR not in sys.path):
    sys.path.insert(0, MIMICKIT_DIR)

import llm.generate as generate
import llm.providers as providers

from anthropic.types import TextBlock
from openai.types.responses import (ResponseOutputMessage, ResponseOutputRefusal, ResponseOutputText,
                                    ResponseReasoningItem)

REF_FILE = os.path.join(MIMICKIT_DIR, "llm", "templates", "references", "location_reference.py")
BANK_FILE = os.path.join(REPO_DIR, "data", "task_code", "state_banks", "location.pt")

with open(REF_FILE, "r", encoding="utf-8") as f:
    GOOD_CODE = f.read()
BAD_CODE = GOOD_CODE.replace("vel_w = 0.4", "vel_w = 0.8") # weights no longer sum to 1


def fenced(code):
    return "Here is the module.\n\n```python\n{}```\n".format(code)


#####################################################################
###=========================fake OpenAI===========================###
#####################################################################

def openai_response(text=None, refusal=None, status="completed", reason=None, n=0,
                    input_tokens=1000, cached=0, written=0, output_tokens=500, reasoning=300):
    content = []
    if (text is not None):
        content.append(ResponseOutputText(type="output_text", text=text, annotations=[]))
    if (refusal is not None):
        content.append(ResponseOutputRefusal(type="refusal", refusal=refusal))
    output = [ResponseReasoningItem(id="rs_{}".format(n), type="reasoning", summary=[],
                                    encrypted_content="SECRET_BLOB_{}".format(n))]
    if (len(content) > 0):
        output.append(ResponseOutputMessage(id="msg_{}".format(n), type="message", role="assistant",
                                            status="completed", content=content))
    usage = types.SimpleNamespace(
        input_tokens=input_tokens, output_tokens=output_tokens,
        input_tokens_details=types.SimpleNamespace(cached_tokens=cached, cache_write_tokens=written),
        output_tokens_details=types.SimpleNamespace(reasoning_tokens=reasoning))
    return types.SimpleNamespace(
        id="resp_{}".format(n), status=status, error=None, output=output, usage=usage, output_text=text or "",
        incomplete_details=(None if (reason is None) else types.SimpleNamespace(reason=reason)))

class FakeOpenAI:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self.responses = self
        return

    def create(self, **kwargs):
        call = dict(kwargs)
        call["input"] = list(kwargs["input"]) # the chat keeps appending to its list
        self.calls.append(call)
        return self._responses.pop(0)


#####################################################################
###=======================fake Anthropic==========================###
#####################################################################

class FakeAnthropic:
    def __init__(self, replies):
        # replies: (text, stop_reason)
        self._replies = list(replies)
        self.calls = []
        self.messages = self
        return

    def stream(self, **kwargs):
        call = dict(kwargs)
        call["messages"] = list(kwargs["messages"])
        self.calls.append(call)
        text, stop_reason = self._replies.pop(0)
        message = types.SimpleNamespace(
            content=[TextBlock(type="text", text=text, citations=None)], stop_reason=stop_reason,
            usage=types.SimpleNamespace(input_tokens=1000, output_tokens=500, cache_creation_input_tokens=0,
                                        cache_read_input_tokens=0))
        return _Stream(message)

class _Stream:
    def __init__(self, message):
        self._message = message
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False
    def get_final_message(self):
        return self._message


#####################################################################
###=============================tests=============================###
#####################################################################

class ProviderTest(unittest.TestCase):
    def test_provider_of(self):
        self.assertEqual(providers.provider_of("claude-haiku-5-5"), providers.PROVIDER_ANTHROPIC)
        self.assertEqual(providers.provider_of("gpt-6.2-sol"), providers.PROVIDER_OPENAI)
        with self.assertRaises(ValueError):
            providers.provider_of("gemini-3")

    def test_costs(self):
        usage = {"input_tokens": 1e6, "output_tokens": 1e6, "cache_creation_input_tokens": 1e6,
                 "cache_read_input_tokens": 1e6}
        expected = {"claude-haiku-5-5": 0.10 + 0.50 + 0.125 + 0.01, "claude-sonnet-5-5": 2 + 10 + 2.5 + 0.2,
                    "gpt-6-luna": 0.10 + 0.50 + 0.125 + 0.01, "gpt-6.2-sol": 2 + 10 + 2.5 + 0.1}
        for model, cost in expected.items():
            self.assertAlmostEqual(providers.calc_cost(model, usage), cost, places=9, msg=model)
        self.assertIsNone(providers.calc_cost("gpt-unknown", usage))

    def test_claude_costs_unchanged(self):
        # the old formula: cache write 1.25x input, cache read 0.1x input
        path = os.path.join(REPO_DIR, "output", "model_compare", "location_v1", "results.jsonl")
        if (not os.path.isfile(path)):
            self.skipTest("no location_v1 results")
        with open(path, "r", encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        n = 0
        for row in rows:
            if (row["model"].startswith("claude-")):
                for a in row["attempt_records"]:
                    self.assertAlmostEqual(providers.calc_cost(row["model"], a["usage"]), a["cost"], places=12)
                    n += 1
        self.assertGreater(n, 0)

    def test_openai_usage_and_stops(self):
        cases = [(openai_response(text="done", cached=200, written=100), providers.STOP_END, "completed"),
                 (openai_response(text="part", status="incomplete", reason="max_output_tokens"),
                  providers.STOP_TRUNCATED, "incomplete:max_output_tokens"),
                 (openai_response(refusal="I can't help with that."), providers.STOP_REFUSAL, "completed"),
                 (openai_response(status="incomplete", reason="content_filter"), providers.STOP_REFUSAL,
                  "incomplete:content_filter")]
        for response, stop, stop_reason in cases:
            chat = providers.start_chat(FakeOpenAI([response]), "gpt-6-luna", "sys", "high", 32000)
            reply = chat.send("hello")
            self.assertEqual((reply.stop, reply.stop_reason), (stop, stop_reason))

        reply = providers.start_chat(FakeOpenAI([cases[0][0]]), "gpt-6-luna", "sys", "high", 32000).send("x")
        self.assertEqual(reply.usage, {"input_tokens": 700, "output_tokens": 500, "cache_creation_input_tokens": 100,
                                       "cache_read_input_tokens": 200, "reasoning_tokens": 300})
        reply = providers.start_chat(FakeOpenAI([cases[2][0]]), "gpt-6-luna", "sys", "high", 32000).send("x")
        self.assertEqual(reply.text, "I can't help with that.")

    def test_openai_request_and_failed_response(self):
        client = FakeOpenAI([openai_response(text="a"), openai_response(text="b", status="failed")])
        chat = providers.start_chat(client, "gpt-6.2-sol", "SYSTEM", "high", 32000)
        chat.send("first")
        call = client.calls[0]
        self.assertEqual(call["model"], "gpt-6.2-sol")
        self.assertEqual(call["instructions"], "SYSTEM")
        self.assertEqual(call["reasoning"], {"effort": "high"})
        self.assertEqual(call["max_output_tokens"], 32000)
        self.assertIs(call["store"], False)
        self.assertEqual(call["include"], ["reasoning.encrypted_content"])
        self.assertNotIn("temperature", call)
        with self.assertRaises(providers.TransientAPIError):
            chat.send("second")


class RetryLoopTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.tmp.name, "s00")

    def tearDown(self):
        self.tmp.cleanup()

    def test_openai_fix_after_failed_check(self):
        client = FakeOpenAI([openai_response(text=fenced(BAD_CODE), n=1, cached=0),
                             openai_response(text=fenced(GOOD_CODE), n=2, input_tokens=3000, cached=1000)])
        rec = generate.generate_until_pass(client, "gpt-6-luna", "Task: Location", BANK_FILE, self.out)

        self.assertEqual(rec["status"], generate.STATUS_PASSED)
        self.assertEqual(rec["attempts"], 2)
        self.assertFalse(rec["first_pass"])
        self.assertTrue(rec["final_code_file"].endswith("attempt_2.py"))

        # the second request carries the first turn, the first reply's items, and the check's message
        second = client.calls[1]["input"]
        self.assertEqual(second[0]["role"], "user")
        self.assertIn("Template (mimickit/llm/templates/task_template.py)", second[0]["content"])
        self.assertEqual([getattr(i, "id", None) for i in second[1:3]], ["rs_1", "msg_1"])
        self.assertEqual(second[1].encrypted_content, "SECRET_BLOB_1")
        self.assertEqual(second[3]["role"], "user")
        self.assertIn(rec["attempt_records"][0]["message"], second[3]["content"])
        self.assertTrue(second[3]["content"].endswith(generate.FIX_REQUEST))

        self.assertEqual(rec["usage"]["cache_read_input_tokens"], 1000)
        self.assertAlmostEqual(rec["cost"], sum(a["cost"] for a in rec["attempt_records"]))

        with open(os.path.join(self.out, "transcript.json"), "r", encoding="utf-8") as f:
            text = f.read()
        transcript = json.loads(text)
        self.assertEqual(transcript["provider"], providers.PROVIDER_OPENAI)
        self.assertEqual(len(transcript["messages"]), 6)
        self.assertNotIn("SECRET_BLOB", text)
        self.assertNotIn("encrypted_content", text)

    def test_openai_truncated_and_refused(self):
        client = FakeOpenAI([openai_response(text="```python\nimport torch", status="incomplete",
                                             reason="max_output_tokens", n=1),
                             openai_response(refusal="No.", n=2)])
        rec = generate.generate_until_pass(client, "gpt-6-luna", "Task", BANK_FILE, self.out)
        self.assertEqual(rec["status"], generate.STATUS_REFUSED)
        self.assertEqual([a["check"] for a in rec["attempt_records"]], ["truncated", "refusal"])
        self.assertEqual(client.calls[1]["input"][-1]["content"], generate.TRUNCATED_MESSAGE)

    def test_openai_failed_response_is_api_error(self):
        client = FakeOpenAI([openai_response(text="x", status="failed")])
        rec = generate.generate_until_pass(client, "gpt-6-luna", "Task", BANK_FILE, self.out)
        self.assertEqual(rec["status"], generate.STATUS_API_ERROR)
        self.assertEqual(rec["attempts"], 0)
        self.assertIn("failed", rec["error"])

    def test_claude_path(self):
        client = FakeAnthropic([("no code here", "end_turn"), (fenced(GOOD_CODE), "end_turn")])
        rec = generate.generate_until_pass(client, "claude-haiku-5-5", "Task: Location", BANK_FILE, self.out)
        self.assertEqual(rec["status"], generate.STATUS_PASSED)
        self.assertEqual([a["check"] for a in rec["attempt_records"]], ["format", None])
        self.assertEqual(sorted(rec.keys()), sorted(["model", "status", "attempts", "first_pass", "final_code_file",
                                                     "final_hash", "cost", "usage", "seconds", "error",
                                                     "attempt_records"]))
        call = client.calls[1]
        self.assertEqual(call["thinking"], {"type": "adaptive"})
        self.assertEqual(call["output_config"], {"effort": "high"})
        self.assertEqual([m["role"] for m in call["messages"]], ["user", "assistant", "user"])
        self.assertEqual(call["messages"][2]["content"], generate.NO_CODE_MESSAGE)
        self.assertTrue(math.isclose(rec["cost"], 2 * providers.calc_cost("claude-haiku-5-5", rec["attempt_records"][0]["usage"])))
        with open(os.path.join(self.out, "transcript.json"), "r", encoding="utf-8") as f:
            transcript = json.load(f)
        self.assertEqual(transcript["provider"], providers.PROVIDER_ANTHROPIC)
        self.assertEqual(transcript["messages"][1]["content"][0]["type"], "text")


if __name__ == "__main__":
    unittest.main()
