import unittest

from core1.training import rng_seed_from_words, select_complete_examples


class TrainingPreparationTests(unittest.TestCase):
    def test_random_key_seed_packing_retains_all_64_bits(self):
        self.assertEqual(rng_seed_from_words([0, 17]), 17)
        self.assertEqual(rng_seed_from_words([12345, 67890]), 53021371337010)
        self.assertEqual(rng_seed_from_words([2 ** 32 - 1, 2 ** 32 - 1]), 2 ** 64 - 1)
        for invalid in ([1], [-1, 0], [0, 2 ** 32], [0, True]):
            with self.assertRaises(ValueError):
                rng_seed_from_words(invalid)

    def test_oversized_traces_are_excluded_whole_instead_of_truncated(self):
        rows = [{"id": "short", "prompt": "original"}, {"id": "trace", "prompt": "all tools and checks"}]
        selected, excluded = select_complete_examples(rows, {"short": 128, "trace": 365}, 128)
        self.assertEqual(selected, [rows[0]])
        self.assertEqual(excluded[0]["tokens"], 365)
        self.assertEqual(rows[1]["prompt"], "all tools and checks")

    def test_no_fitting_examples_stops_before_training(self):
        with self.assertRaises(RuntimeError):
            select_complete_examples([{"id": "trace"}], {"trace": 365}, 128)
