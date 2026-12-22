import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from main import load_and_validate_dataset
from utilities import wer


class DatasetTextTest(unittest.TestCase):
    def load(self, suffix, content):
        with TemporaryDirectory() as directory:
            path = Path(directory) / ("input" + suffix)
            path.write_text(content, encoding="utf-8")
            return load_and_validate_dataset(str(path), {"ref", "hyp"})

    def test_numeric_transcripts_remain_distinct(self):
        for suffix, content in [
            (".csv", "ref,hyp,duration\n007,7,2.5\n"),
            (".jsonl", '{"ref":"007","hyp":"7","duration":2.5}\n'),
        ]:
            with self.subTest(suffix=suffix):
                row = self.load(suffix, content).iloc[0]
                self.assertEqual(wer(row.ref, row.hyp), 1.0)
                self.assertEqual((row.ref, row.hyp), ("007", "7"))
                self.assertEqual(row.duration, 2.5)

    def test_csv_preserves_literal_na_and_silence(self):
        df = self.load(".csv", "ref,hyp\nNA,\n")
        self.assertEqual(df.ref.tolist(), ["NA"])
        self.assertEqual(df.hyp.tolist(), [""])
