import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core1 import experiment_025 as accuracy
from tests.test_experiment_024 import Fake


def bank(label, texts=None):
    return {name: {part: [{'id': f'{part}-{index}', 'date': '2025-01-01', 'text': (texts or {}).get((part, index), f'{label} {part} ' + 'abcdefghij'[index]),
                           'answer': accuracy.DECISIONS[name]['choices'][0]} for index in range(size)]
                   for part, size in (('train', 8), ('dev', 3), ('calibration', 4), ('test', 5))} for name in accuracy.ORDER}


class AccuracyTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        copied = {('train', 0): 'WELLS test   a 12!'}  # The same complaint sent to two banks, written slightly differently.
        for name in ('boa', 'jpm', 'citi', 'wells'):
            path = Path(folder.name) / name
            path.mkdir()
            (path / 'data-all.json').write_text(json.dumps(bank(name, copied if name == 'jpm' else None)))
        for change in (mock.patch.object(accuracy, 'DATA', Path(folder.name)), mock.patch('builtins.print')):
            change.start()
            self.addCleanup(change.stop)

    def test_other_banks_bring_only_training_rows_and_no_held_out_text(self):
        data = accuracy.load('wells')
        found = accuracy.others('wells', data)
        for rows in found.values():
            self.assertEqual({row['id'].split('-')[0] for row in rows}, {'boa', 'jpm', 'citi'})
            self.assertTrue(all('-train-' in row['id'] for row in rows))
            self.assertNotIn('jpm-train-0', [row['id'] for row in rows])
        self.assertEqual({row['id'].split('-')[0] for row in accuracy.others('boa', accuracy.load('boa'))['desk']}, {'jpm', 'citi'})

    def test_targets(self):
        row = {'id': 'x', 'answer': 'yes', 'choices': ['yes', 'no']}
        self.assertEqual(accuracy.target('refund', row, {}), [1.0, 0.0, 0.0, 0.0])
        soft = accuracy.combine([{'refund': {'x': [0.2, 0.8]}}, {'refund': {'x': [0.4, 0.6]}}])
        self.assertEqual([round(value, 6) for value in accuracy.target('refund', row, soft)], [0.65, 0.35, 0.0, 0.0])

    def test_groups_keep_every_item_and_stay_within_room(self):
        lengths = [10, 20, 30, 400, 900, 5000]
        groups = accuracy.split(list(range(6)), lengths, 1000)
        self.assertEqual([item for group in groups for item in group], list(range(6)))
        self.assertTrue(all(len(group) == 1 or max(lengths[item] for item in group) * len(group) <= 1000 for group in groups))

    def test_run_trains_only_on_training_rows_and_scores_everything_at_the_end(self):
        data = accuracy.load('wells')
        for first in (None, accuracy.others('wells', data)):
            core = Fake()
            result = accuracy.run(core, data, 1, first, {}, None)
            self.assertTrue(all('train-' in row['id'] for steps in core.seen for _, row, _ in steps))
            self.assertEqual(set(result['log'][-1]['records']), set(accuracy.ORDER))
            self.assertEqual(len(core.seen), 6 if first else 5)
            self.assertTrue(0 <= accuracy.summarize(result['log'])['accuracy'] <= 1)

    def test_word_counting_may_use_the_other_banks(self):
        def fit(data):
            part = [{'scores': [0.0] + [-1.0] * (len(accuracy.DECISIONS[name]['choices']) - 1), 'gold': 0} for name in ('desk',)]
            size = {name: len(rows['train']) for name, rows in data.items()}
            return {'log': [{'stage': accuracy.ORDER[-1], 'records': {name: {'calibration': part * 5, 'test': part} for name in accuracy.ORDER}}], 'picked': {name: {'dev': {1: size[name]}} for name in size}}
        with mock.patch.object(accuracy.bigger, 'run_tfidf', fit), mock.patch.object(accuracy, 'summarize', lambda log: {'accuracy': 1}):
            picked = accuracy.run_tfidf('wells')['picked']
        self.assertTrue(all(value['other_banks'] for value in picked.values()))


if __name__ == '__main__':
    unittest.main()
