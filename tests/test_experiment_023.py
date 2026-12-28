import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from core1 import experiment_023 as bigger


def raw(number, date, text=None, name='Checking or savings account', issue='Managing an account', sub='Checking account'):
    return {'Complaint ID': str(number), 'Date received': date, 'Product': name, 'Sub-product': sub, 'Issue': issue,
            'Consumer complaint narrative': text or 'word ' + ''.join(chr(97 + int(digit)) for digit in str(number)), 'Company response to consumer': 'Closed with monetary relief' if number % 2 else 'Closed with explanation'}


class BiggerTestTest(unittest.TestCase):
    def build(self, rows):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(bigger, 'DATA', Path(folder)), mock.patch('builtins.print'):
            (Path(folder) / 'a.jsonl').write_text('\n'.join(map(json.dumps, rows)))
            bigger.prepare(folder)
            return bigger.load()

    def rows(self):
        kinds = [('Checking or savings account', 'Managing an account', 'Checking account'), ('Credit card or prepaid card', 'Fees or interest', 'Store credit card'),
                 ('Money transfer, virtual currency, or money service', 'Fraud or scam', 'Mobile or digital wallet')]
        return [raw(1000 * part + 10 * index + kind, date, None, *kinds[kind]) for part, date in enumerate(('2025-01-05', '2025-12-05', '2026-04-05'), 1) for index in range(8) for kind in range(3)]

    def test_splits_follow_dates_and_share_no_text(self):
        copy = raw(9001, '2024-01-01', 'WORD, cabb! 123 XXXX')  # Same words as complaint 2011 or later ones once marks are ignored.
        data = self.build(self.rows() + [copy])
        for parts in data.values():
            self.assertTrue(all(item['date'] < bigger.DEV_FROM for item in parts['train']))
            self.assertTrue(all(item['date'] >= bigger.TEST_FROM for item in parts['test']))
            groups = [{item['id'] for item in items} for items in parts.values()]
            self.assertEqual(len(set.union(*groups)), sum(map(len, groups)))
            self.assertTrue(all(item['answer'] in item['choices'] for items in parts.values() for item in items))

    def test_prepaid_cards_are_left_out(self):
        self.assertIsNone(bigger.product({'Product': 'Credit card or prepaid card', 'Sub-product': 'Payroll card'}))

    def test_schedule_uses_every_new_example_and_a_quarter_replay(self):
        data = self.build(self.rows())
        first = bigger.schedule(data, bigger.ORDER[0], 1, 2)
        self.assertEqual({name for name, _ in first}, {bigger.ORDER[0]})
        later = bigger.schedule(data, bigger.ORDER[4], 1, 3)
        fresh = [row['id'] for name, row in later if name == bigger.ORDER[4]]
        self.assertEqual(sorted(fresh), sorted(3 * [row['id'] for row in data[bigger.ORDER[4]]['train']]))
        self.assertAlmostEqual(1 - len(fresh) / len(later), 0.25, delta=0.02)

    def test_tuning_never_scores_the_test_split(self):
        data, seen = self.build(self.rows()), []
        with mock.patch('builtins.print'):
            bigger.drive(data, 1, 1, lambda name, rows: seen.extend(row['id'] for row in rows) or [{'scores': [0.0, -1.0], 'gold': 0} for _ in rows], lambda steps: None, True, None)
        self.assertFalse(set(seen) & {row['id'] for parts in data.values() for row in parts['test'] + parts['calibration']})


if __name__ == '__main__':
    unittest.main()
