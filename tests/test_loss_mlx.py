"""Tiny CPU-only numerical check; no pretrained weights are loaded."""

import importlib.util
import unittest

from core1.training import supervised_loss


@unittest.skipUnless(importlib.util.find_spec('mlx'), 'MLX numerical test runs locally on Apple Silicon')
class LossMaskNumericalTests(unittest.TestCase):
    def test_selected_projection_matches_loss_and_parameter_gradients(self):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from mlx_lm.models.qwen3_5 import Model, ModelArgs
        sample = {'tokens': [1, 2, 3, 4, 5, 6, 7, 8], 'assistant_spans': [[2, 4], [6, 8]]}
        with mx.stream(mx.cpu):
            for tied, quantized in ((True, False), (False, False), (True, True), (False, True)):
                with self.subTest(tied=tied, quantized=quantized):
                    mx.random.seed(17)
                    model = Model(ModelArgs(model_type='qwen3_5', text_config={
                        'hidden_size': 32, 'intermediate_size': 64, 'num_hidden_layers': 1,
                        'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 8,
                        'vocab_size': 64, 'full_attention_interval': 1, 'tie_word_embeddings': tied,
                        'partial_rotary_factor': 1.0,
                        'rope_parameters': {'rope_type': 'default', 'rope_theta': 10000, 'partial_rotary_factor': 1.0}}))
                    if quantized:
                        nn.quantize(model, group_size=32, bits=4,
                                    class_predicate=lambda path, module: path.endswith(('embed_tokens', 'lm_head')))
                        model.freeze()
                        model.language_model.model.layers[0].self_attn.q_proj.unfreeze()
                    full_loss, full_grads = nn.value_and_grad(model, supervised_loss)(model, sample)
                    selected_loss, selected_grads = nn.value_and_grad(
                        model, lambda m, s: supervised_loss(m, s, projection='selected'))(model, sample)
                    mx.eval(full_loss, selected_loss, full_grads, selected_grads)
                    self.assertAlmostEqual(float(full_loss.item()), float(selected_loss.item()), places=5)
                    before, after = dict(tree_flatten(full_grads)), dict(tree_flatten(selected_grads))
                    self.assertEqual(set(before), set(after))
                    for key in before:
                        self.assertTrue(bool(mx.allclose(before[key], after[key], atol=1e-5, rtol=1e-5).item()), key)

    def test_gradients_only_cover_assistant_call_and_final_reply(self):
        import mlx.core as mx
        sample = {'tokens': [0, 1, 2, 3, 1, 0, 2, 1], 'assistant_spans': [[2, 4], [6, 8]]}
        with mx.stream(mx.cpu):
            logits = mx.zeros((1, 7, 4))
            def loss(value):
                return supervised_loss(lambda tokens: value, sample)
            gradient = mx.grad(loss)(logits)
            mx.eval(gradient)
            # Target positions 2,3,6,7 correspond to logits 1,2,5,6.
            active = [index for index in range(7) if bool(mx.any(gradient[0, index] != 0).item())]
            self.assertEqual(active, [1, 2, 5, 6])
            for index, target in ((1, 2), (2, 3), (5, 2), (6, 1)):
                self.assertLess(float(gradient[0, index, target].item()), 0)
