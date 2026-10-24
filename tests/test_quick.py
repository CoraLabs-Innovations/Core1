from fractions import Fraction
import unittest

from core1.quick import LABELS, category_items, exact, labels_task, ratio_distractors, ratio_task


class QuickTaskTests(unittest.TestCase):
    def test_label_items_are_unique_and_held_out(self):
        items = category_items()
        everything = [item for values in items.values() for item in values]
        self.assertEqual(len(everything), len(set(everything)))
        train, test = labels_task(7)
        self.assertEqual((len(train), len(test)), (125, 40))
        self.assertEqual(train, labels_task(7)[0])
        self.assertFalse({row['item'] for row in train} & {row['item'] for row in test})
        for split in (train, test):
            self.assertEqual({row['answer'] for row in split}, set(LABELS))
            self.assertTrue(all(row['answer'] in row['choices'] and len(row['choices']) == 5 for row in split))

    def test_ratio_choices_are_distinct_and_answers_held_out(self):
        train, test = ratio_task(7)
        self.assertEqual(len(test), 40)
        self.assertFalse({row['answer'] for row in train} & {row['answer'] for row in test})
        for row in train + test:
            self.assertEqual(len(set(Fraction(choice) for choice in row['choices'])), 5)
            self.assertEqual(row['choices'][0], row['answer'])
        self.assertNotIn('1/2', ratio_distractors(1, 2))

    def test_exact_match_allows_only_trivial_wrapping(self):
        self.assertTrue(exact(' Zim. ', 'zim'))
        self.assertTrue(exact('"vok"', 'vok'))
        self.assertFalse(exact('The label is zim', 'zim'))


if __name__ == '__main__':
    unittest.main()
