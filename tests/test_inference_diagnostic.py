"""No pretrained weights: validate the installed sampling-helper contract."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('mlx'), 'MLX available locally only')
class SamplingTests(unittest.TestCase):
    def test_presence_penalty_covers_old_and_recent_tokens_once(self):
        import mlx.core as mx
        from core1.inference_diagnostic import sampling_processors
        with mx.stream(mx.cpu):
            processors = sampling_processors({'presence_penalty': 2.0}, 30, 192)
            tokens = mx.array([1] + [2] * 30 + [3])
            logits = mx.zeros((1, 8))
            for processor in processors:
                logits = processor(tokens, logits)
            self.assertEqual(logits.tolist(), [[0.0, -2.0, -2.0, -2.0, 0.0, 0.0, 0.0, 0.0]])
            self.assertEqual(sampling_processors({}, 30, 192), [])
