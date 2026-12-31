import unittest
from tools.evaluate import compare


class Evaluation(unittest.TestCase):
    def test_labels_are_anonymous_and_omissions_cost_errors(self):
        ref = {"turns": [
            dict(start=0, end=2, speaker="a", text="Сайн уу"),
            dict(start=1, end=3, speaker="b", text="Hello"),
            dict(start=4, end=5, speaker="a", text="again")]}
        hyp = {"turns": [dict(ref["turns"][0], speaker=7, start=.2),
                         dict(ref["turns"][1], speaker=3)]}
        scores = compare(ref, hyp)
        self.assertAlmostEqual(scores["speaker_turn_accuracy"], 2/3)
        self.assertAlmostEqual(scores["mean_onset_error_seconds"], .1)
        self.assertEqual(scores["wer"], .25)
        hyp["turns"][1]["speaker"] = 7
        self.assertAlmostEqual(compare(ref, hyp)["speaker_turn_accuracy"], 1/3)
