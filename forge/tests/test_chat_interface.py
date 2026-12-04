from __future__ import annotations

import unittest

from fastapi import HTTPException

from forge.engine.llm_engine import LLMEngine
from forge.entrypoints import openai_api


class _Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "rendered"


class EngineChatTest(unittest.TestCase):
    def _engine(self):
        engine = object.__new__(LLMEngine)
        engine.tokenizer = _Tokenizer()
        return engine

    def test_chat_reuses_engine_generate(self):
        engine = self._engine()
        seen = {}

        def generate(prompts, params, verbose=True):
            seen.update(prompt=prompts[0], params=params, verbose=verbose)
            return [{"text": "答案"}]

        engine.generate = generate
        result = engine.chat([{"role": "user", "content": "问题"}], max_tokens=8)
        self.assertEqual(result, "答案")
        self.assertEqual(seen["prompt"], "rendered")
        self.assertEqual(seen["params"].max_tokens, 8)
        self.assertFalse(seen["verbose"])

    def test_chat_stream_yields_only_incremental_text(self):
        engine = self._engine()
        engine.generate_stream = lambda prompt, params: iter(
            ({"text": "你", "finished": False}, {"text": "好", "finished": True})
        )
        chunks = list(engine.chat_stream([{"role": "user", "content": "hi"}]))
        self.assertEqual(chunks, ["你", "好"])


class _FakeLLM:
    def chat(self, messages, **sampling):
        return "统一回复"

    def chat_stream(self, messages, **sampling):
        yield "统一"
        yield "回复"

    def close(self):
        pass


class ServingTest(unittest.TestCase):
    def setUp(self):
        self.old_llm = openai_api._llm
        self.old_name = openai_api._model_name
        openai_api._llm = _FakeLLM()
        openai_api._model_name = "test-model"

    def tearDown(self):
        openai_api._llm = self.old_llm
        openai_api._model_name = self.old_name

    @staticmethod
    def _request(stream=False):
        return openai_api.ChatCompletionRequest(
            messages=[{"role": "user", "content": "你好"}], stream=stream
        )

    def test_non_stream_chat(self):
        response = openai_api.chat_completions(self._request())
        self.assertEqual(response["choices"][0]["message"]["content"], "统一回复")

    def test_stream_chat_emits_sse(self):
        events = list(openai_api._sse_chat([], {}, "test-model"))
        self.assertIn("统一", events[0])
        self.assertEqual(events[-1], "data: [DONE]\n\n")

    def test_raw_completion_requires_completion_engine(self):
        request = openai_api.CompletionRequest(prompt="hello")
        with self.assertRaises(HTTPException) as caught:
            openai_api.completions(request)
        self.assertEqual(caught.exception.status_code, 501)


if __name__ == "__main__":
    unittest.main()
