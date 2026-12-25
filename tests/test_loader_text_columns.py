"""Numeric transcripts must survive dataset loading (issue #25)."""

import json
from pathlib import Path

from main import load_and_validate_dataset


def test_csv_keeps_leading_zeros(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    path.write_text("ref,hyp\n007,7\n", encoding="utf-8")

    df = load_and_validate_dataset(str(path), {"ref", "hyp"})

    assert df["ref"].astype(str).tolist() == ["007"]
    assert df["hyp"].astype(str).tolist() == ["7"]


def test_jsonl_keeps_leading_zeros(tmp_path: Path) -> None:
    path = tmp_path / "sample.jsonl"
    path.write_text(json.dumps({"ref": "007", "hyp": "7"}) + "\n", encoding="utf-8")

    df = load_and_validate_dataset(str(path), {"ref", "hyp"})

    assert df["ref"].astype(str).tolist() == ["007"]


def test_csv_keeps_literal_na_and_empty_cells(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    path.write_text("ref,hyp,context\n007,,NA\n", encoding="utf-8")

    df = load_and_validate_dataset(str(path), {"ref", "hyp", "context"})

    assert df["hyp"].tolist() == [""]
    assert df["context"].tolist() == ["NA"]
