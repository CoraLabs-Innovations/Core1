from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core1 import experiment_020
from core1.experiment_020 import TEST_COUNT, TEST_NOUNS, TEST_RESIDUAL, assess, audit_sample, grade, select_targets, test_cases, trailing_value
from core1.probability_bank import TEST_COUNT as TEST_COUNT_019, TEST_NOUNS as TEST_NOUNS_019, TRAIN_COUNT, TRAIN_NOUNS, TRAIN_RESIDUAL, excluded_answers, generate


class TrailingJsonGradingTests(unittest.TestCase):
    def test_accepts_only_a_final_json_object(self):
        accepted = ['{"answer":"1/2"}', ' {"explanation":"x","answer":"2/4"} ',
                    'Work: 3/6.\n```json\n{\n  "answer": "1/2"\n}\n```', 'Steps.\n```\n{"answer": "0.5"}\n```',
                    'Earlier {"answer":"1/3"} then final {"answer":"1/2"}', 'Nested.\n{"answer":"1/2","detail":{"n":1}}']
        for text in accepted:
            self.assertTrue(grade(text, '1/2')['content_correct'], text)
        rejected = ['The answer is 1/2.', '{"answer":"1/2"} so the answer is 1/2.', '```json\n{"probability":"1/2"}\n```',
                    '```python\n{"answer":"1/2"}\n```', '{"answer":"1/2"', '{"answer":"1/2","answer":"1/2"}',
                    '{"answer":"about 1/2"}', '{"answer":0.5}', '{"answer":"1/0"}', '```json\n{"explanation":"1/2","answer":"1/3"}\n```',
                    '[{"answer":"1/2"}]']
        for text in rejected:
            self.assertFalse(grade(text, '1/2')['content_correct'], text)
        self.assertFalse(grade('{"answer":"1/2"}', '1/2', 'length')['content_correct'])

    def test_strict_grading_is_reported_separately(self):
        fenced = grade('Work.\n```json\n{"explanation":"e","answer":"1/2"}\n```', '1/2')
        self.assertTrue(fenced['content_correct'])
        self.assertFalse(fenced['strict_correct'])
        self.assertTrue(grade('{"explanation":"e","answer":"1/2"}', '1/2')['strict_correct'])
        self.assertEqual(trailing_value('```json\n{"answer":"3/9"}\n```'), Fraction(1, 3))


class Experiment020DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test = test_cases()

    def test_fresh_test_is_deterministic_balanced_and_disjoint(self):
        self.assertEqual(self.test, test_cases())
        self.assertEqual(len(self.test), 48)
        self.assertEqual({(row['subtype'], row['wording']) for row in self.test},
                         {(name, wording) for name in ('count_ratio', 'residual_weight') for wording in range(4)})
        earlier = {Fraction(row['target_response']['answer']) for items in generate().values() for row in items} | excluded_answers()
        values = {Fraction(row['expected']) for row in self.test}
        self.assertEqual(len(values), 48)
        self.assertFalse(values & earlier)
        self.assertTrue(all(row['id'].startswith('probability-020-test20-') for row in self.test))

    def test_test_wordings_and_nouns_are_new(self):
        old = {text for text, _ in TEST_COUNT_019 + TRAIN_COUNT} | set(TRAIN_RESIDUAL)
        self.assertFalse({text for text, _ in TEST_COUNT} & old)
        self.assertFalse(set(TEST_RESIDUAL) & old)
        previous = {noun for nouns in (TRAIN_NOUNS, TEST_NOUNS_019) for pair in nouns['pairs'] for noun in pair}
        self.assertFalse({noun for pair in TEST_NOUNS['pairs'] for noun in pair} & previous)

    def test_target_selection_keeps_only_correct_complete_responses(self):
        def row(i, split, subtype, correct, finish='stop'):
            text = '```json\n' + json.dumps({'answer': '1/2' if correct else '1/3'}) + '\n```'
            return {'id': f'{split}-{subtype}-{i}', 'split': split, 'subtype': subtype, 'grade': grade(text, '1/2', finish)}
        rows = ([row(i, 'train', 'count_ratio', i % 2 == 0) for i in range(60)] + [row(i, 'train', 'residual_weight', True) for i in range(30)]
                + [row(i, 'validation', name, True) for name in ('count_ratio', 'residual_weight') for i in range(6)]
                + [row(99, 'train', 'residual_weight', True, 'length')])
        minimum = {'train_per_subtype': 25, 'validation_per_subtype': 5}
        kept, counts, enough = select_targets(rows, minimum)
        self.assertTrue(enough)
        self.assertEqual(counts['train'], {'count_ratio': 30, 'residual_weight': 30})
        self.assertNotIn('train-residual_weight-99', {row['id'] for row in kept})
        self.assertFalse(select_targets(rows, {'train_per_subtype': 31, 'validation_per_subtype': 5})[2])
        sample = audit_sample(kept)
        self.assertEqual(len(sample), 20)
        self.assertEqual(sample, audit_sample(kept))


class Experiment020GateTests(unittest.TestCase):
    gate = {'minimum_candidate_correct': 36, 'minimum_gain_over_base': 8, 'minimum_per_subtype': 15, 'minimum_complete': 44,
            'maximum_memorized_wrong_answers': 2}

    def rows(self, correct, wrong='1/3', fenced=True):
        result = []
        for i in range(48):
            answer = json.dumps({'answer': '1/2' if correct(i) else wrong})
            text = ('Work.\n```json\n' + answer + '\n```') if fenced else answer
            result.append({'id': str(i), 'subtype': 'count_ratio' if i < 24 else 'residual_weight', 'wording': i % 4,
                           'prompt_sha256': str(i), 'response': text, 'tokens': [0] * (300 if fenced else 20), 'grade': grade(text, '1/2')})
        return result

    def test_gate_uses_equal_budget_trailing_json(self):
        base = self.rows(lambda i: i % 2 == 0)
        good = self.rows(lambda i: i % 12 != 0)
        result = assess(base, good, self.gate, {Fraction(1, 4)}, 1.0, 0.5)
        self.assertTrue(result['passed'], result['checks'])
        self.assertEqual(result['output_tokens']['base']['median'], 300)
        # Switching from fenced to bare JSON cannot create a gain under trailing-JSON grading.
        restyled = assess(base, self.rows(lambda i: i % 2 == 0, fenced=False), self.gate, set(), 1.0, 0.5)
        self.assertFalse(restyled['checks']['gain'])
        self.assertEqual(restyled['summaries']['candidate']['strict_correct'], 24)

    def test_gate_rejects_regression_memorization_and_loss_increase(self):
        base = self.rows(lambda i: i % 2 == 0 or i >= 24)
        lopsided = self.rows(lambda i: i < 24 or i % 3 == 0)
        self.assertFalse(assess(base, lopsided, self.gate, set(), 1.0, 0.5)['checks']['no_subtype_regression'])
        base = self.rows(lambda i: i % 2 == 0)
        memorized = assess(base, self.rows(lambda i: i % 12 != 0, wrong='1/4'), self.gate, {Fraction(1, 4)}, 1.0, 0.5)
        self.assertEqual(len(memorized['memorized_wrong_answers']), 4)
        self.assertFalse(memorized['passed'])
        self.assertFalse(assess(base, self.rows(lambda i: i % 12 != 0), self.gate, set(), 1.0, 1.5)['passed'])
        with self.assertRaises(ValueError):
            assess(base, self.rows(lambda i: True)[:-1], self.gate, set(), 1.0, 0.5)


class Experiment020ApprovalTests(unittest.TestCase):
    def test_training_requires_matching_human_review_for_this_run(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / 'run-a'
            run_dir.mkdir()
            targets = [{'id': f'{split}-{name}-{i}', 'split': split, 'subtype': name}
                       for split, size in (('train', 10), ('validation', 3)) for name in ('count_ratio', 'residual_weight') for i in range(size)]
            (run_dir / 'targets.json').write_text(json.dumps(targets))
            (run_dir / 'metadata.json').write_text(json.dumps({'status': 'awaiting_review'}))
            with patch.object(experiment_020, 'LEDGER', Path(directory) / 'reviews.json'):
                self.assertFalse(experiment_020.approved(run_dir))
                with self.assertRaises(ValueError):
                    experiment_020.record_review(run_dir, 'Reviewer', 'accept', '')
                experiment_020.record_review(run_dir, 'Reviewer', 'accept', 'Read audit sample')
                self.assertTrue(experiment_020.approved(run_dir))
                other = Path(directory) / 'run-b'
                other.mkdir()
                (other / 'targets.json').write_text(json.dumps(targets))
                self.assertFalse(experiment_020.approved(other))
                (run_dir / 'targets.json').write_text(json.dumps(targets[:-1]))
                self.assertFalse(experiment_020.approved(run_dir))
                (run_dir / 'targets.json').write_text(json.dumps(targets))
                experiment_020.record_review(run_dir, 'Reviewer', 'reject', 'Revoked')
                self.assertFalse(experiment_020.approved(run_dir))
                (run_dir / 'metadata.json').write_text(json.dumps({'status': 'training'}))
                with self.assertRaisesRegex(ValueError, 'awaiting review'):
                    experiment_020.record_review(run_dir, 'Reviewer', 'accept', 'Late')


if __name__ == '__main__':
    unittest.main()
