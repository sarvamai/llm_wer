import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

# Stub heavy optional dependencies so the cache logic can be tested offline.
for _name in [
    "openai",
    "google",
    "google.oauth2",
    "google.oauth2.service_account",
    "google.auth",
    "google.auth.transport",
    "google.auth.transport.requests",
    "tqdm",
    "joblib",
    "jsonlines",
    "vertexai",
    "vertexai.generative_models",
    "indicnlp",
    "indicnlp.normalize",
    "indicnlp.normalize.indic_normalize",
    "transformers",
    "gspread",
    "gspread.exceptions",
    "numpy",
    "pandas",
]:
    if _name not in sys.modules:
        _module = MagicMock()
        _module.__path__ = []
        sys.modules[_name] = _module

_utilities = types.ModuleType("utilities")
_utilities.wer = MagicMock()
_utilities.cer = MagicMock()
_utilities.IndicNormalizer = MagicMock
_utilities.push_to_sheet = MagicMock()
sys.modules["utilities"] = _utilities

_llm_api = types.ModuleType("llm_api")
_llm_api.ChatCompletionsAPI = object
sys.modules["llm_api"] = _llm_api

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main  # noqa: E402


class FakeAPI:
    def __init__(
        self,
        model_name="model-a",
        temperature=0.0,
        system_prompt=None,
        max_tokens=None,
        endpoint="https://example.test/v1",
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.base_url = endpoint
        self.client = SimpleNamespace(base_url=endpoint)
        self.queued = []
        self.prompts = []
        self.calls = 0

    def append_to_request_queue(
        self,
        prompt,
        key=None,
        schema=None,
        temperature=None,
        system_prompt=None,
        audio_path=None,
    ):
        self.prompts.append(prompt)
        self.queued.append(
            {
                "prompt": prompt,
                "key": key,
                "schema": schema,
                "temperature": temperature,
                "system_prompt": system_prompt,
            }
        )

    def generate_responses_from_queue(
        self,
        output_file_path=None,
        retry_temp=0.5,
        input_file_path=None,
        delete_input_file=False,
    ):
        self.calls += 1
        successful = []
        for request in self.queued:
            result = {
                "key": request["key"],
                "response": {
                    "equivalent": True,
                    "reasoning": f"judged by {self.model_name}",
                },
                "status": "success",
            }
            successful.append(result)
            if output_file_path:
                with open(output_file_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        self.queued = []
        return successful, []


class CacheConfigTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._original_file = main.__file__
        main.__file__ = str(Path(self._tmp.name) / "main.py")
        self.segments = {("ref", "pred"): [{"row_idx": 0, "segment_idx": 0}]}

    def tearDown(self):
        main.__file__ = self._original_file
        self._tmp.cleanup()

    def _cache_file(self):
        return Path(self._tmp.name) / "outputs" / "cache" / "demo_cache.jsonl"

    def test_unchanged_settings_reuse_cached_result(self):
        api = FakeAPI(model_name="model-a")
        first, _ = main.query_llm_for_equivalence(self.segments, "demo", api)
        self.assertEqual(api.calls, 1)

        second, _ = main.query_llm_for_equivalence(self.segments, "demo", api)
        self.assertEqual(api.calls, 1)
        self.assertEqual(second, first)

    def test_legacy_cache_entry_without_fingerprint_is_ignored(self):
        cache_file = self._cache_file()
        cache_file.parent.mkdir(parents=True)
        cache_file.write_text(
            json.dumps(
                {
                    "key": {"reference": "ref", "prediction": "pred"},
                    "response": {"equivalent": True, "reasoning": "legacy"},
                    "status": "success",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        api = FakeAPI(model_name="model-a")
        success, _ = main.query_llm_for_equivalence(self.segments, "demo", api)
        self.assertEqual(api.calls, 1)
        self.assertEqual(success[0]["response"]["reasoning"], "judged by model-a")

    def test_switching_config_a_b_a_reuses_a_original_result(self):
        api_a = FakeAPI(model_name="model-a")
        success_a, _ = main.query_llm_for_equivalence(self.segments, "demo", api_a)
        self.assertEqual(api_a.calls, 1)
        self.assertEqual(success_a[0]["response"]["reasoning"], "judged by model-a")

        api_b = FakeAPI(model_name="model-b")
        success_b, _ = main.query_llm_for_equivalence(self.segments, "demo", api_b)
        self.assertEqual(api_b.calls, 1)
        self.assertEqual(success_b[0]["response"]["reasoning"], "judged by model-b")

        api_a_again = FakeAPI(model_name="model-a")
        success_a_again, _ = main.query_llm_for_equivalence(
            self.segments, "demo", api_a_again
        )
        self.assertEqual(api_a_again.calls, 0)
        self.assertEqual(
            success_a_again[0]["response"]["reasoning"], "judged by model-a"
        )

    def test_changing_model_does_not_reuse_cached_judgment(self):
        api_a = FakeAPI(model_name="model-a")
        main.query_llm_for_equivalence(self.segments, "demo", api_a)
        self.assertEqual(api_a.calls, 1)

        api_b = FakeAPI(model_name="model-b")
        success_b, _ = main.query_llm_for_equivalence(self.segments, "demo", api_b)
        self.assertEqual(api_b.calls, 1)
        self.assertEqual(success_b[0]["response"]["reasoning"], "judged by model-b")

    def test_changing_temperature_does_not_reuse_cached_judgment(self):
        api = FakeAPI(model_name="model-a", temperature=0.0)
        main.query_llm_for_equivalence(self.segments, "demo", api)
        self.assertEqual(api.calls, 1)

        api.temperature = 0.7
        main.query_llm_for_equivalence(self.segments, "demo", api)
        self.assertEqual(api.calls, 2)

    def test_changing_system_prompt_does_not_reuse_cached_judgment(self):
        api = FakeAPI(model_name="model-a", system_prompt="system A")
        main.query_llm_for_equivalence(self.segments, "demo", api)
        self.assertEqual(api.calls, 1)

        api.system_prompt = "system B"
        main.query_llm_for_equivalence(self.segments, "demo", api)
        self.assertEqual(api.calls, 2)

    def test_changing_max_tokens_does_not_reuse_cached_judgment(self):
        api = FakeAPI(model_name="model-a", max_tokens=100)
        main.query_llm_for_equivalence(self.segments, "demo", api)
        self.assertEqual(api.calls, 1)

        api.max_tokens = 200
        main.query_llm_for_equivalence(self.segments, "demo", api)
        self.assertEqual(api.calls, 2)

    def test_changing_endpoint_does_not_reuse_cached_judgment(self):
        api = FakeAPI(model_name="model-a", endpoint="https://a.example.test/v1")
        main.query_llm_for_equivalence(self.segments, "demo", api)
        self.assertEqual(api.calls, 1)

        api.client.base_url = "https://b.example.test/v1"
        api.base_url = "https://b.example.test/v1"
        main.query_llm_for_equivalence(self.segments, "demo", api)
        self.assertEqual(api.calls, 2)

    def test_changing_prompt_template_does_not_reuse_cached_judgment(self):
        api = FakeAPI(model_name="model-a")
        main.query_llm_for_equivalence(self.segments, "demo", api)
        self.assertEqual(api.calls, 1)

        original_prompt = main.PROMPT_TEMPLATE
        main.PROMPT_TEMPLATE = original_prompt + "\nchanged prompt"
        try:
            main.query_llm_for_equivalence(self.segments, "demo", api)
        finally:
            main.PROMPT_TEMPLATE = original_prompt
        self.assertEqual(api.calls, 2)

    def test_fingerprint_does_not_change_prompt_or_result_processing(self):
        api = FakeAPI(model_name="model-a")
        success, _ = main.query_llm_for_equivalence(self.segments, "demo", api)

        expected_prompt = main.build_prompt(
            {"reference": "ref", "prediction": "pred"}
        )
        self.assertEqual(api.prompts, [expected_prompt])
        self.assertNotIn("config_fingerprint", api.prompts[0])

        equivalent_flags, log_records = main.process_llm_responses(
            success, self.segments
        )
        self.assertEqual(equivalent_flags, {(0, 0): True})
        self.assertEqual(log_records[0]["reference"], "ref")
        self.assertEqual(log_records[0]["prediction"], "pred")


if __name__ == "__main__":
    unittest.main()
