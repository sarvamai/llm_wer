import unittest

import pandas as pd

from main import extract_unique_segments, reconstruct_and_score
from utilities import cer, wer


class ReconstructionTest(unittest.TestCase):
    def test_unjudged_gaps_preserve_transcripts_and_error_rates(self):
        for reference, prediction in [
            ("a b", "a x b"),
            ("a x b", "a b"),
            ("a b", "x a b y"),
            ("x a b y", "a b"),
            ("एक दो", "एक और दो"),
            ("", ""),
        ]:
            with self.subTest(reference=reference, prediction=prediction):
                df = pd.DataFrame([{"norm_reference": reference, "norm_prediction": prediction}])
                segments, pending = extract_unique_segments(df)
                self.assertFalse(pending)
                row = reconstruct_and_score(df, segments, {}).iloc[0]
                self.assertEqual(row["corrected_reference"], reference)
                self.assertEqual(row["corrected_prediction"], prediction)
                self.assertEqual(row["corrected_cer"], cer(reference, prediction))
                self.assertEqual(row["corrected_wer"], wer(reference, prediction))

    def test_equivalent_replacement_next_to_a_gap(self):
        df = pd.DataFrame([{"norm_reference": "one two three", "norm_prediction": "1 two extra three"}])
        segments, _ = extract_unique_segments(df)
        row = reconstruct_and_score(df, segments, {(0, 0): True}).iloc[0]
        self.assertEqual(row["corrected_reference"], "one two three")
        self.assertEqual(row["corrected_prediction"], "one two extra three")
        self.assertEqual(row["corrected_cer"], cer("one two three", "one two extra three"))
