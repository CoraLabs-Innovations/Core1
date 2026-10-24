import copy
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core1.seed_data import candidates
from core1.single_task import approved_training, assess, evaluation_cases, grade, model_parameter_counts, plan_digest, verify_plan


class SingleTaskTests(unittest.TestCase):
    def test_holdouts_are_deterministic_balanced_and_numerically_unseen(self):
        training = [row for row in candidates() if row['category'] == 'probability']
        rows = evaluation_cases(training)
        self.assertEqual(rows, evaluation_cases(training))
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({row['id'] for row in rows}), 40)
        self.assertEqual(len({row['expected'] for row in rows}), 40)
        self.assertFalse({Fraction(row['expected']) for row in rows} & {Fraction(row['target_response']['answer']) for row in training})
        for subtype in ('count_ratio', 'residual_weight'):
            subset = [row for row in rows if row['subtype'] == subtype]
            self.assertEqual(len(subset), 20)
            self.assertEqual({i: sum(row['wording'] == i for row in subset) for i in range(4)}, {i: 5 for i in range(4)})
        for row in rows:
            n = row['numerator'] if row['known_weights'] is None else row['denominator'] - sum(row['known_weights'])
            self.assertEqual(Fraction(row['expected']), Fraction(n, row['denominator']))

    def test_content_and_format_are_separate_without_answer_mining(self):
        correct = grade('{"answer":"1/2"}', '1/2')
        self.assertTrue(correct['content_correct'])
        self.assertFalse(correct['format_valid'])
        self.assertTrue(grade('0.5', '1/2')['content_correct'])
        self.assertFalse(grade('0.5', '1/2')['fraction_syntax'])
        self.assertTrue(grade(' {"answer":"2/4","explanation":"Two of four."} ', '1/2')['strict_correct'])
        for text in ('The answer is 1/2.', '{"answer":"1/3","explanation":"Actually 1/2"}',
                     '{"answer":"1/3","answer":"1/2"}', '1/0', 'NaN', '[1,2]'):
            self.assertFalse(grade(text, '1/2')['content_correct'], text)
        self.assertFalse(grade('1/2', '1/2', 'length')['content_correct'])

    def test_gate_requires_gain_coverage_format_and_loss(self):
        def row(i, correct):
            return {'id': str(i), 'subtype': 'count_ratio' if i < 20 else 'residual_weight',
                    'prompt_sha256': str(i), 'grade': grade(json.dumps({'answer': '1/2' if correct else '1/3', 'explanation': 'Reason.'}), '1/2')}
        before = [row(i, i % 2 == 0) for i in range(40)]
        after = [row(i, i % 4 != 3) for i in range(40)]
        gate = {'minimum_correct': 28, 'minimum_gain': 8, 'minimum_per_subtype': 12, 'minimum_format_valid': 36}
        self.assertTrue(assess(before, after, gate, 2., 1.)['passed'])
        self.assertFalse(assess(before, before, gate, 2., 1.)['passed'])
        self.assertFalse(assess(before, after, gate, 2., 3.)['passed'])
        changed = copy.deepcopy(after)
        changed[0]['prompt_sha256'] = 'different'
        with self.assertRaises(ValueError):
            assess(before, changed, gate, 2., 1.)
        with self.assertRaises(ValueError):
            assess(before[:-1], after, gate, 2., 1.)

    def test_missing_approval_cannot_be_replaced_by_automatic_checks(self):
        with patch('core1.single_task.approved_rows', return_value=[]):
            with self.assertRaisesRegex(ValueError, 'human acceptance'):
                approved_training()

    def test_plan_and_prepared_examples_fail_closed(self):
        from core1.runtime import sha256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'examples.json').write_text('[]')
            plan = {'inputs': {}, 'generated': {'examples.json': sha256(root / 'examples.json')}, 'approved_hashes': {}}
            metadata = {'plan': plan, 'plan_sha256': plan_digest(plan)}
            (root / 'metadata.json').write_text(json.dumps(metadata))
            with patch('core1.single_task.approved_training', return_value=[]):
                self.assertEqual(verify_plan(root), metadata)
                (root / 'examples.json').write_text('[1]')
                with self.assertRaisesRegex(ValueError, 'Prepared data'):
                    verify_plan(root)
            metadata['plan']['extra'] = True
            (root / 'metadata.json').write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'Frozen plan'):
                verify_plan(root)

    @unittest.skipUnless(importlib.util.find_spec('mlx'), 'Optional local MLX integration')
    def test_tiny_adapter_update_and_reload_use_declared_api(self):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten
        from mlx_lm.models.qwen3_5 import Model, ModelArgs
        from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters
        from core1.training import supervised_loss
        args = ModelArgs(model_type='qwen3_5', text_config={
            'hidden_size': 32, 'intermediate_size': 64, 'num_hidden_layers': 1,
            'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 8,
            'vocab_size': 64, 'full_attention_interval': 1, 'tie_word_embeddings': True,
            'rope_parameters': {'rope_type': 'default', 'rope_theta': 10000, 'partial_rotary_factor': 1.0}})
        parameters = {'num_layers': 1, 'fine_tune_type': 'lora',
                      'lora_parameters': {'rank': 4, 'scale': 8., 'dropout': 0., 'keys': ['mlp.down_proj']}}
        with mx.stream(mx.cpu), tempfile.TemporaryDirectory() as directory:
            model = Model(args)
            nn.quantize(model, group_size=32, bits=4)
            base_count = model_parameter_counts(model)['total_model_parameters']
            model.freeze()
            linear_to_lora_layers(model, 1, parameters['lora_parameters'])
            self.assertEqual(model_parameter_counts(model), {'base_model_parameters': base_count,
                             'adapter_parameters': 384, 'total_model_parameters': base_count + 384})
            sample = {'tokens': [1, 2, 3, 4], 'assistant_spans': [[2, 4]]}
            value, grads = nn.value_and_grad(model, lambda m: supervised_loss(m, sample, 'selected'))(model)
            grads, norm = optim.clip_grad_norm(grads, 1.)
            optimizer = optim.Adam(learning_rate=1e-4)
            optimizer.update(model, grads)
            mx.eval(value, norm, model.trainable_parameters(), optimizer.state)
            self.assertGreater(float(norm.item()), 0)
            saved = dict(tree_flatten(model.trainable_parameters()))
            self.assertTrue(all(key.endswith(('lora_a', 'lora_b')) for key in saved))
            path = Path(directory)
            mx.save_safetensors(str(path / 'adapters.safetensors'), saved)
            (path / 'adapter_config.json').write_text(json.dumps(parameters))
            fresh = Model(args)
            nn.quantize(fresh, group_size=32, bits=4)
            load_adapters(fresh, str(path))
            restored = dict(tree_flatten(fresh.parameters()))
            self.assertTrue(all(bool(mx.all(value == restored[key]).item()) for key, value in saved.items()))


if __name__ == '__main__':
    unittest.main()
