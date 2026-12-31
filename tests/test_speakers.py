import unittest
from webapp.server import build_turns


class Speakers(unittest.TestCase):
    def test_overlap_tie_and_distant_unknown(self):
        words = [{"text": str(i), "start": i, "end": i + .5} for i in [0, 1, 8, 20]]
        data = build_turns([{"words": words}], [(0, 1.1, 4), (0, 1.8, 5), (20, 21, 4)])
        self.assertEqual([t["speaker"] for t in data["turns"]], [0, 1, None, 0])
        self.assertEqual(data["speakers"][0]["words"], 2)

    def test_ambiguous_gap_stays_unassigned(self):
        data = build_turns([dict(text="hello", start=1, end=2)], [(0,1,1),(2,3,2)])
        self.assertIsNone(data["turns"][0]["speaker"])
