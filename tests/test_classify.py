import unittest
from classify import compare, probabilities, tokenize

class AttributionTests(unittest.TestCase):
    def test_known_source_and_reversal(self):
        a = probabilities(["train", "train", "track"])
        b = probabilities(["garden", "garden", "leaf"])
        self.assertGreater(compare(a, b, ["train", "track"]), 0)
        self.assertLess(compare(b, a, ["train", "track"]), 0)
    def test_tie_for_identical_models(self):
        p = probabilities(["one", "two"])
        self.assertEqual(compare(p, p, ["one", "absent"]), 0)
    def test_empty_input_rejected(self):
        with self.assertRaises(ValueError): probabilities([])
        with self.assertRaises(ValueError): compare({"one": 1}, {"two": 1}, [])
    def test_vocabulary_and_stage_directions(self):
        self.assertEqual(tokenize("[ENTERS] Train, GARDEN!", {"train"}), ["train"])

if __name__ == "__main__": unittest.main()
