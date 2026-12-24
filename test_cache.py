import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import main


class CacheTests(unittest.TestCase):
    def test_only_failed_segments_are_retried(self):
        for status in ("api_error", "parse_error"):
            with self.subTest(status=status), TemporaryDirectory() as tmp:
                key = {"reference": "two", "prediction": "2"}
                failed = {"key": key, "status": status, "response": None}
                cached = {
                    "key": {"reference": "one", "prediction": "1"},
                    "status": "success",
                    "response": {"equivalent": True},
                }
                recovered = {**cached, "key": key}
                cache = Path(tmp) / "outputs" / "cache" / "sample_cache.jsonl"
                cache.parent.mkdir(parents=True)
                cache.write_text("".join(json.dumps(row) + "\n" for row in (cached, failed)))
                api = Mock()
                api.generate_responses_from_queue.return_value = ([recovered], [])
                segments = {("one", "1"): [], ("two", "2"): []}

                with patch.object(main, "__file__", str(Path(tmp) / "main.py")):
                    successes, errors = main.query_llm_for_equivalence(segments, "sample", api)

                api.append_to_request_queue.assert_called_once()
                self.assertEqual(api.append_to_request_queue.call_args.kwargs["key"], key)
                self.assertEqual(successes, [cached, recovered])
                self.assertEqual(errors, [])
