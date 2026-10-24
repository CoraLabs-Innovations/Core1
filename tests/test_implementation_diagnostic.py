import copy
import importlib.util
import unittest
from types import SimpleNamespace

from core1.implementation_diagnostic import paired_results, text_weights


class ImplementationDiagnosticTests(unittest.TestCase):
    def test_only_expected_namespaces_are_accepted(self):
        value = object()
        self.assertEqual(text_weights({'language_model.model.weight': value, 'vision_tower.weight': object()}),
                         {'language_model.model.weight': value})
        for weights in ({}, {'vision_tower.weight': value}, {'language_model.weight': value, 'unknown': value}):
            with self.assertRaises(ValueError):
                text_weights(weights)

    def test_pairing_and_prompt_validation(self):
        left = [{'id': 'a', 'prompt_tokens': [1], 'generated_tokens': [2], 'response': 'a', 'grade': {'correct': False}}]
        right = copy.deepcopy(left)
        right[0]['grade']['correct'] = True
        self.assertEqual(paired_results(left, right)['wins'], ['a'])
        self.assertEqual(paired_results(left, right)['identical_generated_tokens'], 1)
        for changed in ([], [{**right[0], 'id': 'b'}], [{**right[0], 'prompt_tokens': [3]}]):
            with self.assertRaises(ValueError):
                paired_results(left, changed)


@unittest.skipUnless(importlib.util.find_spec('mlx_vlm'), 'Optional isolated MLX VLM numerical checks')
class VLMNumericalTests(unittest.TestCase):
    def test_strict_load_and_chunked_prefill(self):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from mlx_vlm.models.qwen3_5.config import ModelConfig
        from mlx_vlm.models.qwen3_5.language import LanguageModel
        from core1.implementation_diagnostic import prepare_vlm_model, vlm_generate
        raw = {'model_type': 'qwen3_5', 'vision_config': {},
            'quantization': {'bits': 4, 'group_size': 32, 'mode': 'affine'},
            'text_config': {'model_type': 'qwen3_5_text', 'hidden_size': 32, 'intermediate_size': 64,
                'linear_num_value_heads': 4, 'linear_num_key_heads': 4, 'linear_key_head_dim': 32,
                'linear_value_head_dim': 32, 'linear_conv_kernel_dim': 4, 'num_hidden_layers': 4,
                'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 8,
                'rms_norm_eps': 1e-6, 'vocab_size': 64, 'max_position_embeddings': 128,
                'tie_word_embeddings': True, 'full_attention_interval': 4,
                'rope_parameters': {'type': 'default', 'rope_theta': 10000,
                    'partial_rotary_factor': 1.0, 'mrope_section': [2, 1, 1]}}}
        mx.random.seed(17)
        cfg = ModelConfig.from_dict(copy.deepcopy(raw))
        source = LanguageModel(cfg.text_config, cfg)
        nn.quantize(source, **raw['quantization'],
                    class_predicate=lambda path, module: path.endswith('embed_tokens'))
        weights = {'language_model.' + key: value for key, value in tree_flatten(source.parameters())}
        model, info = prepare_vlm_model(copy.deepcopy(raw), weights)
        self.assertTrue(info['strict_load'])
        tokens = mx.array([[1, 2, 3, 4, 5, 6]])
        full = model(tokens, cache=model.make_cache()).logits[:, -1]
        mx.eval(full)
        model._position_ids = model._rope_deltas = None
        cache = model.make_cache()
        model(tokens[:, :3], cache=cache, skip_logits=True)
        mx.eval([entry.state for entry in cache])
        chunked = model(tokens[:, 3:], cache=cache).logits[:, -1]
        self.assertTrue(bool(mx.allclose(full, chunked, atol=1e-4, rtol=1e-4).item()))
        class Detokenizer:
            def reset(self):
                self.text = ''

            def add_token(self, token):
                self.text += str(token) + ','

            def finalize(self):
                pass

        tokenizer = SimpleNamespace(detokenizer=Detokenizer(), eos_token_ids=set(range(64)))
        stopped = vlm_generate(model, tokenizer, tokens[0].tolist(), 3, 3)
        self.assertEqual(stopped[:3], ('', [int(mx.argmax(full[0]).item())], 'stop'))
        tokenizer.eos_token_ids = set()
        first = vlm_generate(model, tokenizer, tokens[0].tolist(), 3, 3)
        repeated = vlm_generate(model, tokenizer, tokens[0].tolist(), 3, 3)
        self.assertEqual(first[:3], repeated[:3])
        self.assertEqual(len(first[1]), 3)
        self.assertEqual(first[2], 'length')
        missing = dict(weights)
        missing.pop('language_model.model.norm.weight')
        with self.assertRaises(ValueError):
            prepare_vlm_model(copy.deepcopy(raw), missing)
