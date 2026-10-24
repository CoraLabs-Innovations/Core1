from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core1 import experiment_021
from core1.experiment_021 import DATA_SEEDS, LABELS, REPLAY, TRAINING_SEEDS, assess, audit_sample, generate, permutation_p, phase_names, select
from core1.quick import CATEGORIES as QUICK_CATEGORIES, labels_task, ratio_task

SPEC = json.loads((Path(__file__).resolve().parents[1] / 'configs/experiment-021.json').read_text())


class Experiment021DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generate()

    def test_bank_is_deterministic_and_sized_per_seed(self):
        self.assertEqual(self.rows, generate())
        self.assertEqual(len({row['id'] for row in self.rows}), len(self.rows))
        for seed in DATA_SEEDS:
            self.assertEqual(len(select(self.rows, seed, 'labels', 'train')), 125)
            self.assertEqual(len(select(self.rows, seed, 'labels', 'test')), 40)
            self.assertEqual(len(select(self.rows, seed, 'ratio', 'train')), 200)
            self.assertEqual(len(select(self.rows, seed, 'ratio', 'test')), 80)
        self.assertEqual((tuple(SPEC['data']['data_seeds']), tuple(SPEC['data']['training_seeds']), tuple(SPEC['arms']['replay_fractions'])),
                         (DATA_SEEDS, TRAINING_SEEDS, REPLAY))

    def test_splits_hold_out_items_and_answers(self):
        for seed in DATA_SEEDS:
            train, test = select(self.rows, seed, 'labels', 'train'), select(self.rows, seed, 'labels', 'test')
            self.assertFalse({row['item'] for row in train} & {row['item'] for row in test})
            self.assertEqual({row['category'] for row in test}, set(experiment_021.CATEGORIES))
            self.assertTrue(all(sum(row['category'] == name for row in test) == 8 for name in experiment_021.CATEGORIES))
            train, test = select(self.rows, seed, 'ratio', 'train'), select(self.rows, seed, 'ratio', 'test')
            self.assertFalse({row['answer'] for row in train} & {row['answer'] for row in test})
            self.assertEqual(len({row['answer'] for row in test}), 80)
            for row in train + test:
                self.assertEqual(row['choices'][0], row['answer'])
                self.assertEqual(len({Fraction(choice) for choice in row['choices']}), 5)
        splits = [frozenset(row['item'] for row in select(self.rows, seed, 'labels', 'test')) for seed in DATA_SEEDS]
        self.assertEqual(len(set(splits)), 3)

    def test_everything_is_fresh_relative_to_exploration(self):
        exploration_items = {word for words in QUICK_CATEGORIES.values() for word in words.split()}
        labels = [row for row in self.rows if row['task'] == 'labels']
        self.assertFalse({row['item'] for row in labels} & exploration_items)
        self.assertFalse(set(LABELS) & {row['answer'] for row in labels_task(7)[0]})
        exploration_retention = {row['answer'] for row in ratio_task(7)[1]}
        self.assertFalse({row['answer'] for row in self.rows if row['task'] == 'ratio' and row['split'] == 'test'} & exploration_retention)
        exploration_prompts = {row['prompt'] for row in labels_task(7)[0] + ratio_task(7)[0]}
        self.assertFalse({row['prompt'] for row in self.rows} & exploration_prompts)

    def test_audit_sample_and_phase_order_are_fixed(self):
        sample = audit_sample(self.rows)
        self.assertEqual(len(sample), 20)
        self.assertEqual(sum(row['task'] == 'labels' for row in sample), 10)
        names = phase_names()
        self.assertEqual(len(names), 30)
        self.assertEqual(names[:3], ['before-211', 'before-212', 'before-213'])
        self.assertIn('run-213-23-r25', names)

    def test_bank_requires_matching_human_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            bank, ledger = Path(directory) / 'bank.jsonl', Path(directory) / 'reviews.json'
            with patch.object(experiment_021, 'BANK_PATH', bank), patch.object(experiment_021, 'REVIEW_PATH', ledger), \
                    patch.object(experiment_021, 'generate', return_value=self.rows):
                with self.assertRaisesRegex(ValueError, 'missing'):
                    experiment_021.approved_bank()
                bank.write_text(experiment_021.bank_text(self.rows))
                ledger.write_text(json.dumps({'schema_version': 1, 'reviews': []}))
                with self.assertRaisesRegex(ValueError, 'human acceptance'):
                    experiment_021.approved_bank()
                experiment_021.record_review('Reviewer', 'accept', 'Read generator and audit sample')
                self.assertEqual(len(experiment_021.approved_bank()), len(self.rows))
                experiment_021.record_review('Reviewer', 'reject', 'Revoked')
                with self.assertRaisesRegex(ValueError, 'human acceptance'):
                    experiment_021.approved_bank()


class Experiment021GateTests(unittest.TestCase):
    def matrix(self, retention, learning=lambda replay: 0.95):
        before = {seed: {'retention': 0.75, 'learning': 0.2} for seed in DATA_SEEDS}
        runs = [{'data_seed': data, 'train_seed': train, 'replay': replay, 'learning': learning(replay),
                 'retention': retention(replay, train), 'generation': 0.9}
                for data in DATA_SEEDS for train in TRAINING_SEEDS for replay in REPLAY]
        return before, runs

    def test_permutation_p_is_exact(self):
        self.assertAlmostEqual(permutation_p([0.1] * 9), 1 / 512)
        self.assertEqual(permutation_p([0.0] * 9), 1.0)
        self.assertAlmostEqual(permutation_p([1, -1]), 3 / 4)

    def test_gate_passes_clear_replay_benefit(self):
        result = assess(*self.matrix(lambda replay, train: 0.55 + replay + 0.01 * (train % 3)), SPEC)
        self.assertTrue(result['passed'], result['checks'])
        self.assertEqual(result['outcome'], 'replay_gate_passed')
        self.assertAlmostEqual(result['replay_benefit']['0.25']['mean'], 0.25)

    def test_gate_fails_small_benefit_or_learning_cost(self):
        small = assess(*self.matrix(lambda replay, train: 0.55 + replay / 5), SPEC)
        self.assertFalse(small['checks']['replay_benefit'])
        costly = assess(*self.matrix(lambda replay, train: 0.55 + replay, learning=lambda replay: 0.95 - replay / 2), SPEC)
        self.assertFalse(costly['checks']['learning_cost'])
        self.assertFalse(costly['passed'])

    def test_no_forgetting_is_inconclusive_not_failure(self):
        result = assess(*self.matrix(lambda replay, train: 0.74), SPEC)
        self.assertEqual(result['outcome'], 'inconclusive_insufficient_forgetting')
        self.assertFalse(result['passed'])

    def test_incomplete_matrix_is_rejected(self):
        before, runs = self.matrix(lambda replay, train: 0.6)
        with self.assertRaises(ValueError):
            assess(before, runs[:-1], SPEC)


if __name__ == '__main__':
    unittest.main()
