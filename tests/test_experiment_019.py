from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core1 import probability_bank
from core1.experiment_019 import answer_value, assess, mcnemar, should_stop
from core1.probability_bank import TEST_COUNT, TEST_RESIDUAL, TRAIN_COUNT, TRAIN_RESIDUAL, audit_sample, excluded_answers, generate
from core1.single_task import grade


class ProbabilityBankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generate()

    def test_bank_is_deterministic_sized_and_balanced(self):
        self.assertEqual(self.rows, generate())
        for split, size in (('train', 120), ('validation', 20), ('test', 24)):
            for subtype in ('count_ratio', 'residual_weight'):
                self.assertEqual(sum(row['subtype'] == subtype for row in self.rows[split]), size)
        train = self.rows['train']
        self.assertEqual(sum(row['reducible'] for row in train), 120)
        for subtype in ('count_ratio', 'residual_weight'):
            for wording in range(6):
                kinds = {row['reducible'] for row in train if row['subtype'] == subtype and row['wording'] == wording}
                self.assertEqual(kinds, {False, True})
        test = self.rows['test']
        self.assertEqual({(row['subtype'], row['wording']) for row in test},
                         {(subtype, wording) for subtype in ('count_ratio', 'residual_weight') for wording in range(4)})

    def test_answers_are_disjoint_irreducible_and_independently_correct(self):
        values = {split: {Fraction(row['target_response']['answer']) for row in items} for split, items in self.rows.items()}
        self.assertFalse(values['test'] & (values['train'] | values['validation']))
        self.assertFalse(values['train'] & values['validation'])
        self.assertFalse(values['test'] & excluded_answers())
        self.assertEqual(len(values['test']), 48)
        for row in self.rows['test']:
            spec = row['specification']
            denominator = spec.get('denominator', spec.get('total'))
            self.assertTrue(11 <= denominator <= 39)
            self.assertEqual(Fraction(row['target_response']['answer']).denominator, denominator)
        for row in (row for items in self.rows.values() for row in items):
            spec = row['specification']
            if row['subtype'] == 'count_ratio':
                expected = Fraction(spec['numerator'], spec['denominator'])
            else:
                expected = Fraction(spec['total'] - sum(spec['known']), spec['total'])
                self.assertTrue(all(weight >= 1 for weight in spec['known']))
            self.assertEqual(Fraction(row['target_response']['answer']), expected)
            self.assertTrue(row['prompt'].endswith(' Answer an exact fraction.'))
            self.assertIn(row['target_response']['answer'], row['target_response']['explanation'])

    def test_test_wordings_and_nouns_never_appear_in_training(self):
        train_text = ' '.join(row['prompt'] for row in self.rows['train'] + self.rows['validation'])
        for noun in ('pears', 'enamel', 'cranes', 'vials', 'lottery entries', 'sensor', 'applications', 'library', 'north', 'oak', 'Saturn'):
            self.assertNotIn(noun, train_text)
        self.assertFalse({text for text, _ in TEST_COUNT} & {text for text, _ in TRAIN_COUNT})
        self.assertFalse(set(TEST_RESIDUAL) & set(TRAIN_RESIDUAL))

    def test_audit_sample_covers_every_training_cell(self):
        sample = audit_sample(self.rows)
        self.assertEqual(len(sample), 28)
        self.assertEqual(len({row['id'] for row in sample}), 28)
        cells = {(row['subtype'], row['wording'], row['reducible']) for row in sample if row['split'] == 'train'}
        self.assertEqual(len(cells), 24)
        self.assertEqual(sum(row['split'] == 'validation' for row in sample), 4)

    def test_bank_requires_matching_human_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            bank, ledger = Path(directory) / 'bank.jsonl', Path(directory) / 'reviews.json'
            with patch.object(probability_bank, 'BANK_PATH', bank), patch.object(probability_bank, 'REVIEW_PATH', ledger), \
                    patch.object(probability_bank, 'generate', return_value=self.rows):
                with self.assertRaisesRegex(ValueError, 'missing'):
                    probability_bank.approved_bank()
                bank.write_text(probability_bank.bank_text(self.rows))
                ledger.write_text(json.dumps({'schema_version': 1, 'reviews': []}))
                with self.assertRaisesRegex(ValueError, 'human acceptance'):
                    probability_bank.approved_bank()
                with self.assertRaises(ValueError):
                    probability_bank.record_review('Reviewer', 'accept', ' ')
                probability_bank.record_review('Reviewer', 'accept', 'Read generator and audit sample')
                self.assertEqual(len(probability_bank.approved_bank()), 280)
                probability_bank.record_review('Reviewer', 'reject', 'Revoked')
                with self.assertRaisesRegex(ValueError, 'human acceptance'):
                    probability_bank.approved_bank()
                probability_bank.record_review('Reviewer', 'accept', 'Accepted again')
                bank.write_text(bank.read_text().replace('"1/', '"2/', 1))
                with self.assertRaisesRegex(ValueError, 'differs'):
                    probability_bank.approved_bank()


class Experiment019Tests(unittest.TestCase):
    def test_answer_value_matches_grading_without_mining(self):
        for text, expected in (('{"explanation":"x","answer":"2/4"}', Fraction(1, 2)), ('0.25', Fraction(1, 4)),
                               ('The answer is 1/2.', None), ('{"explanation":"1/2","answer":"so 1/3"}', None), ('1/0', None)):
            self.assertEqual(answer_value(text), expected, text)
            self.assertEqual(grade(text, '1/2')['content_correct'], expected == Fraction(1, 2), text)

    def test_mcnemar_is_exact_two_sided(self):
        self.assertEqual(mcnemar(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar(8, 0), 2 / 256)
        self.assertAlmostEqual(mcnemar(10, 2), 2 * (1 + 12 + 66) / 4096)

    def test_stopping_rule_uses_patience_on_relative_improvement(self):
        rule = {'minimum_relative_improvement': 0.01, 'patience_checks': 2}
        self.assertFalse(should_stop([1.0, 0.8, 0.7], rule))
        self.assertFalse(should_stop([1.0, 0.8, 0.799], rule))
        self.assertTrue(should_stop([1.0, 0.8, 0.799, 0.81], rule))
        self.assertFalse(should_stop([1.0, 0.8, 0.799, 0.7], rule))

    def test_gate_compares_candidate_128_with_base_512_and_counts_memorization(self):
        gate = {'minimum_candidate_128_correct': 36, 'minimum_gain_over_base_512': 8, 'minimum_per_subtype_128': 16,
                'minimum_format_valid_128': 44, 'maximum_memorized_wrong_answers': 2}

        def rows(correct, wrong='1/3'):
            return [{'id': str(i), 'subtype': 'count_ratio' if i < 24 else 'residual_weight', 'wording': i % 4,
                     'split': 'test', 'prompt_sha256': str(i),
                     'response': (text := json.dumps({'explanation': 'Reason.', 'answer': '1/2' if correct(i) else wrong})),
                     'grade': grade(text, '1/2')} for i in range(48)]

        base = rows(lambda i: i % 2 == 0)
        good = {'baseline-128': rows(lambda i: False), 'baseline-512': base,
                'candidate-128': rows(lambda i: i % 12 != 0), 'candidate-512': rows(lambda i: i % 12 != 0)}
        result = assess(good, gate, {Fraction(1, 4)}, 1.0, 0.5)
        self.assertTrue(result['passed'], result['checks'])
        self.assertFalse(assess(good, gate, {Fraction(1, 4)}, 1.0, 1.5)['passed'])
        memorized = dict(good, **{'candidate-128': rows(lambda i: i % 12 != 0, wrong='1/4')})
        result = assess(memorized, gate, {Fraction(1, 4)}, 1.0, 0.5)
        self.assertEqual(len(result['memorized_wrong_answers']), 4)
        self.assertFalse(result['checks']['memorization'])
        concise_only = dict(good, **{'baseline-512': rows(lambda i: i % 12 != 0)})
        self.assertFalse(assess(concise_only, gate, set(), 1.0, 0.5)['checks']['gain_over_base_512'])
        changed = dict(good, **{'candidate-512': good['candidate-512'][:-1]})
        with self.assertRaises(ValueError):
            assess(changed, gate, set(), 1.0, 0.5)


if __name__ == '__main__':
    unittest.main()
