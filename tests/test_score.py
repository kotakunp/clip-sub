import tempfile
import unittest
from pathlib import Path
from tools.score import extract_text


class Scoring(unittest.TestCase):
    def test_keep_numeric_and_mixed_script_captions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.srt"
            path.write_text("1\n00:00:00,000 --> 00:00:01,000\n123\n\n2\n00:00:02,000 --> 00:00:05,000\nСайн уу Team 42\n", encoding="utf-8")
            self.assertEqual(extract_text(path), "123\nСайн уу Team 42")
