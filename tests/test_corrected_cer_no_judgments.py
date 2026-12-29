"""With no equivalence decisions, corrected texts and scores must equal the originals (issue #23)."""

import pandas as pd

from main import extract_unique_segments, reconstruct_and_score
from utilities import cer


def _score(reference: str, prediction: str):
    df = pd.DataFrame([{"norm_reference": reference, "norm_prediction": prediction}])
    segments, pending = extract_unique_segments(df)
    return reconstruct_and_score(df, segments, {}).iloc[0], pending


def test_insertion_keeps_reference_unchanged():
    row, pending = _score("a b", "a x b")
    assert not pending

    assert row["corrected_reference"] == "a b"
    assert row["corrected_prediction"] == "a x b"
    assert row["corrected_cer"] == cer("a b", "a x b")


def test_deletion_keeps_prediction_unchanged():
    row, pending = _score("a x b", "a b")
    assert not pending

    assert row["corrected_reference"] == "a x b"
    assert row["corrected_prediction"] == "a b"
    assert row["corrected_cer"] == cer("a x b", "a b")


def test_substitution_is_unchanged():
    # A substitution does go to the model, so no judgment means it stays as-is.
    row, pending = _score("a b", "a c")
    assert pending

    assert row["corrected_reference"] == "a b"
    assert row["corrected_prediction"] == "a c"
