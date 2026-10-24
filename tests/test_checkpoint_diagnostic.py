import json
from pathlib import Path
import tempfile
import unittest

from core1.checkpoint_diagnostic import check_candidate, check_template, compare_rows, parameter_count


class CheckpointTests(unittest.TestCase):
    def test_size_and_precision_are_enforced(self):
        cfg = {'model_type': 'qwen3', 'hidden_size': 2048, 'intermediate_size': 6144, 'vocab_size': 151936,
               'head_dim': 128, 'num_attention_heads': 16, 'num_key_value_heads': 8, 'num_hidden_layers': 28,
               'tie_word_embeddings': True, 'quantization': {'bits': 4}, 'quantization_config': {'bits': 4}}
        self.assertEqual(parameter_count(cfg), 1720574976)
        self.assertEqual(parameter_count({**cfg, 'tie_word_embeddings': False}), 1720574976 + 151936 * 2048)
        spec = {'candidate_parameter_count': 1720574976, 'maximum_parameters': 2000000000}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'config.json').write_text(json.dumps(cfg))
            self.assertEqual(check_candidate(path, spec), 1720574976)
            for changed in ({**spec, 'maximum_parameters': 100}, {**spec, 'candidate_parameter_count': 10}):
                with self.assertRaises(ValueError):
                    check_candidate(path, changed)
            (path / 'config.json').write_text(json.dumps({**cfg, 'quantization': {'bits': 8}}))
            with self.assertRaisesRegex(ValueError, '4-bit'):
                check_candidate(path, spec)

    def test_ignored_thinking_switch_is_rejected(self):
        class Tokenizer:
            def __init__(self, supports):
                self.supports = supports

            def apply_chat_template(self, messages, **kwargs):
                return 'assistant\n' + ('<think>\n\n</think>\n\n' if self.supports and not kwargs['enable_thinking'] else '')
        check_template(Tokenizer(True))
        with self.assertRaises(ValueError):
            check_template(Tokenizer(False))

    def test_cross_model_pairing_allows_different_tokens_but_not_ids(self):
        left = [{'id': 'a', 'grade': {'correct': False}, 'prompt_tokens': [1], 'generated_tokens': [2]}]
        right = [{'id': 'a', 'grade': {'correct': True}, 'prompt_tokens': [3], 'generated_tokens': [4]}]
        paired = compare_rows(left, right)
        self.assertEqual(paired['wins'], ['a'])
        self.assertEqual(paired['identical_prompt_tokens'], 0)
        for before, after in ((left, []), (left + left, right + right), ([], [])):
            with self.assertRaises(ValueError):
                compare_rows(before, after)
