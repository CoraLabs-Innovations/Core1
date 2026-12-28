import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core1 import experiment_026 as change


def fake(name, kinds=40, each=100):
    """Kinds that are easy to tell apart, each with a few words that only some of its cases use."""
    rng = np.random.default_rng(len(name))
    centres = rng.normal(size=(kinds, 64))
    rows, features = [], []
    for kind in range(kinds):
        for at in range(each):
            letters = ''.join('abcdefghij'[int(digit)] for digit in str(kind))
            extra = ' '.join(f'{word}{letters}' for word in ('weekly', 'abroad', 'refund') if rng.random() < 0.5)
            rows.append({'text': f'topic{letters} question {at} {extra}', 'kind': f'kind_{kind}'})
            features.append(centres[kind] + 0.6 * rng.normal(size=64))
    return change.Cases(name, rows, np.array(features))


class RuleChangeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = fake('clinc')
        cls.items = {kind: change.rounds(cls.cases, list(range(40)), 6, 5, change=kind) for kind in ('one', 'group', 'partial')}

    def test_prepare_drops_repeats_ambiguous_and_rare(self):
        rows = [(f'case number {at}', 'a') for at in range(100)] + [('Case  number 1!', 'a'), ('case number 2', 'b')] + [(f'rare {at}', 'b') for at in range(10)]
        kept = change.prepare(rows)
        self.assertEqual({row['kind'] for row in kept}, {'a'})
        self.assertEqual(len(kept), 99)

    def test_rounds_follow_the_rule_and_never_share_cases(self):
        for kind, items in self.items.items():
            for item in items:
                stored, reviewed, asked = (set(item[key]) for key in ('stored', 'reviewed', 'asked'))
                self.assertFalse(stored & reviewed or stored & asked or reviewed & asked)
                self.assertEqual(len(reviewed), change.REVIEWED)
                new = {now for row, now in zip(item['asked'][:item['changed']], item['asked_now'])}
                self.assertEqual(len(new), 1)
                self.assertEqual({int(self.cases.kind[row]) in item['moved'] for row in item['asked'][:item['changed']]}, {True})
                old = {int(self.cases.kind[row]): team for row, team in zip(item['stored'], item['stored_old'])}
                for row, now in list(zip(item['asked'], item['asked_now']))[item['changed']:]:
                    self.assertEqual(now, old[int(self.cases.kind[row])])
                self.assertEqual(len(item['moved']), 2 if kind == 'group' else 1)
                self.assertEqual('contain the word' in item['rule'], kind == 'partial')

    def test_choosing_changes_only_the_reviewed_cases(self):
        chosen = change.rounds(self.cases, list(range(40)), 6, 5, 'chosen', 'one')
        for left, right in zip(self.items['one'], chosen):
            self.assertEqual([left[key] for key in ('stored', 'asked', 'asked_now', 'asked_old', 'rule')], [right[key] for key in ('stored', 'asked', 'asked_now', 'asked_old', 'rule')])
            self.assertEqual(len(set(right['reviewed'])), change.REVIEWED)

    def test_methods_never_read_the_answers_they_are_scored_on(self):
        practice = [(self.cases, item) for item in change.rounds(self.cases, list(range(40)), 20, 9)]
        methods = {**change.SIMPLE, 'practised': change.practised_scorer(practice)}
        for item in self.items['one'][:2]:
            hidden = {**item, 'asked_now': None, 'moved': None, 'rule': None, 'share': None, 'changed': None}
            for name, method in methods.items():
                found = method(self.cases, hidden)
                self.assertTrue(all(len(value) == len(item['asked']) for value in found.values()), name)
                self.assertEqual(found, method(self.cases, item))

    def test_a_third_of_each_kind_of_change(self):
        self.assertEqual([item['change'] for item in change.rounds(self.cases, list(range(40)), 6, 3)], [*change.CHANGES] * 2)

    def test_scores(self):
        item = {'asked_now': [1, 1, 0, 0], 'changed': 2, 'share': 0.25}
        self.assertEqual(change.marks(item, [1, 0, 0, 0]), {'changed': 50, 'same': 100, 'score': 75, 'plain': 87.5})
        self.assertEqual(change.best_setting([[{'a': {'score': 1}, 'b': {'score': 3}}], [{'a': {'score': 4}, 'b': {'score': 3}}]]), 'b')
        spread = change.interval([{'moved': [at]} for at in range(30)], [2.0] * 30)
        self.assertEqual((spread.min(), spread.max()), (2, 2))

    def test_answers_are_tuned_on_held_back_kinds_and_reported(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(change, 'OUT', Path(folder)), mock.patch.object(change, 'load', lambda name: fake(name, 100)), \
                mock.patch.object(change, 'ROUNDS', {'held': 6, 'final': 6}), mock.patch('builtins.print'):
            for area in ('held', 'final'):
                change.simple(area, 16)
            result = change.report('final')
            self.assertEqual(set(result['random']), {*change.SIMPLE, 'practised-scorer'})
            change.show(result)
            for review in ('random', 'chosen'):
                for seed in (1, 2, 3):
                    result[review][f'core1-r1-s{seed}'] = result[review]['perfect-re-marking']
            found = change.verdict(result, 'core1-r1')
            json.dumps(found)
            self.assertNotIn(found['best_rival'], ('perfect-re-marking', 'core1-r1-s1'))
            self.assertAlmostEqual(found['lead'], found['core1']['score'] - found['rival']['score'])
            self.assertLessEqual(found['interval'][0], found['lead'])
            self.assertEqual(found['passed'], all(found['checks'].values()))


class ReaderTest(unittest.TestCase):
    """A tiny random model with the real family's layers: checks the shortcuts, not the quality."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from peft import LoraConfig  # noqa: F401
            from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig
        except ImportError as error:
            raise unittest.SkipTest(str(error))
        folder = change.ROOT / 'artifacts/hub' / change.BASES['2b'] / 'snapshots'
        if not folder.exists():
            raise unittest.SkipTest('No local tokenizer')
        torch.manual_seed(0)
        config = Qwen3_5TextConfig(vocab_size=248320, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                   layer_types=['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'])
        cls.reader = change.Reader.__new__(change.Reader)
        cls.reader.torch, cls.reader.seed, cls.reader.rate, cls.reader.device = torch, 1, 1e-2, 'cpu'
        cls.reader.tokenizer = AutoTokenizer.from_pretrained(next(folder.iterdir()), local_files_only=True)
        cls.reader.finish(Qwen3_5ForCausalLM(config).float(), True)
        cls.cases = fake('clinc')
        cls.items = change.rounds(cls.cases, list(range(40)), 4, 5)

    def test_shared_reading_equals_reading_everything_again(self):
        torch, reader, item = self.reader.torch, self.reader, self.items[0]
        together = reader.ask(self.cases, item, group=7)
        start = reader.head + change.intro(self.cases, item)
        with torch.no_grad():
            for at in (0, 5, 29):
                ids = reader.tokens(start) + reader.tokens(change.question(self.cases, item, at) + reader.tail)
                line = reader.letters_at(reader.body(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0, -1:])[0]
                np.testing.assert_allclose(together[at, :item['teams']], line[:item['teams']].log_softmax(-1).numpy(), atol=1e-3)

    def test_practice_sheets_do_not_show_answers_and_training_moves_the_adapter(self):
        import random
        item = self.items[0]
        ids, places, answers, teams = self.reader.sheet(self.cases, item, random.Random(0))
        self.assertEqual((len(places), len(answers)), (8, 8))
        other = {**item, 'asked_now': [(answer + 1) % teams for answer in item['asked_now']]}
        self.assertEqual(ids, self.reader.sheet(self.cases, other, random.Random(0))[0])
        first = self.reader.tokens(self.reader.head + change.intro(self.cases, item))
        self.assertEqual(ids[:len(first)], first)
        with mock.patch('builtins.print'):
            losses = self.reader.learn([(self.cases, item) for item in self.items] * 10)
        self.assertLess(losses[-1], losses[0])


if __name__ == '__main__':
    unittest.main()
