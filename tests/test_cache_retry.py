"""A cached failure must not count as a judgment (issue #27)."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import main

KEY = {"reference": "two", "prediction": "2"}
FAILED = {"key": KEY, "status": "api_error", "response": None, "error": "timeout"}
VALID = {"key": KEY, "status": "success", "response": {"equivalent": True}}


def _run(rows):
    with TemporaryDirectory() as tmp, patch.object(main, "__file__", str(Path(tmp) / "main.py")):
        cache = Path(tmp) / "outputs" / "cache"
        cache.mkdir(parents=True)
        (cache / "demo_cache.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        api = Mock()
        api.generate_responses_from_queue.return_value = ([VALID], [])
        success, errors = main.query_llm_for_equivalence({("two", "2"): []}, "demo", api)
        return api.append_to_request_queue.call_count, success, errors


def test_cached_api_error_is_queried_again():
    queued, success, errors = _run([FAILED])

    assert queued == 1
    assert [item["status"] for item in success] == ["success"]
    assert errors == []


def test_success_row_wins_over_an_earlier_error():
    queued, success, _ = _run([FAILED, VALID])

    assert queued == 0
    assert [item["status"] for item in success] == ["success"]


def test_plain_cache_hit_still_makes_no_calls():
    queued, success, _ = _run([VALID])

    assert queued == 0
    assert [item["status"] for item in success] == ["success"]
