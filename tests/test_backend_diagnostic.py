import importlib.util
import unittest
from types import SimpleNamespace

from core1.backend_diagnostic import audit_row, generated_text_tokens, numerical_difference
from core1.responses import grade_generation


class BackendTests(unittest.TestCase):
    def test_audit_detects_prompt_decode_and_grade_drift(self):
        class Tokenizer:
            bos_token = None
            eos_token_ids = {99}

            def apply_chat_template(self, messages, **kwargs):
                return [1, 2] if kwargs['tokenize'] else 'prompt'

            def encode(self, text, **kwargs):
                return [1, 2]

        class Raw:
            def encode(self, text, **kwargs):
                return SimpleNamespace(ids=[1, 2])

            def decode(self, tokens, **kwargs):
                return 'prompt' if tokens == [1, 2] else '36'

        case = {'id': 'a', 'prompt': 'Calculate', 'answer_kind': 'exact', 'expected': '36'}
        row = {'raw_prompt': 'prompt', 'prompt_tokens': [1, 2], 'generated_tokens': [3, 99],
               'response': '36', 'finish_reason': 'stop',
               'grade': grade_generation('36', case, 'stop', 'answer_only')}
        self.assertTrue(audit_row(row, case, Tokenizer(), Raw())['passed'])
        for changed, key in (({**row, 'raw_prompt': 'wrong'}, 'raw_prompt_equal'),
                             ({**row, 'response': 'wrong'}, 'response_decode_equal'),
                             ({**row, 'grade': {}}, 'grade_equal')):
            result = audit_row(changed, case, Tokenizer(), Raw())
            self.assertFalse(result['passed'])
            self.assertFalse(result['checks'][key])

    def test_only_terminal_eos_is_removed(self):
        self.assertEqual(generated_text_tokens([5, 6, 99], 'stop', {99}), [5, 6])
        self.assertEqual(generated_text_tokens([5, 6], 'length', {99}), [5, 6])
        for tokens, finish in (([], 'stop'), ([5], 'stop'), ([99], 'length'), ([5], None)):
            with self.assertRaises(ValueError):
                generated_text_tokens(tokens, finish, {99})

    @unittest.skipUnless(importlib.util.find_spec('mlx'), 'Apple Silicon device smoke check')
    def test_explicit_cpu_and_metal_quantized_matmul(self):
        import mlx.core as mx
        original = mx.default_device()
        try:
            for device in (mx.cpu, mx.gpu):
                mx.set_default_device(device)
                with mx.stream(mx.new_stream(device)):
                    inputs = mx.array([[1., 2., 3., 4.] * 16])
                    packed, scales, biases = mx.quantize(mx.ones((8, 64)), group_size=64, bits=4)
                    output = mx.quantized_matmul(inputs, packed, scales, biases,
                                                transpose=True, group_size=64, bits=4)
                    self.assertEqual(output.tolist(), [[160.] * 8])
                    self.assertEqual(mx.default_device(), device)
        finally:
            mx.set_default_device(original)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'Optional numerical dependency')
    def test_numerical_differences_and_nonfinite_are_reported(self):
        values = list(range(12))
        same = numerical_difference(values, values)
        self.assertEqual(same['max_absolute_difference'], 0)
        self.assertEqual(same['top_ten_overlap'], 10)
        self.assertFalse(same['flagged'])
        changed = numerical_difference(values, values[::-1])
        self.assertFalse(changed['argmax_equal'])
        self.assertTrue(changed['flagged'])
        self.assertFalse(numerical_difference(values, [float('nan')] * 12)['finite'])
        with self.assertRaises(ValueError):
            numerical_difference(values, values[:10])
