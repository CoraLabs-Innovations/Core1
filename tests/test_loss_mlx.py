"""Tiny CPU-only numerical check; no pretrained weights are loaded."""

import importlib.util
import unittest

from core1.training import supervised_loss


@unittest.skipUnless(importlib.util.find_spec('mlx'), 'MLX numerical test runs locally on Apple Silicon')
class LossMaskNumericalTests(unittest.TestCase):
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
