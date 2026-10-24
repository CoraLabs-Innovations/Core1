import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

from core1.kernel_diagnostic import error_metrics, json_finite, make_inputs, read_header, read_rows, unpack_affine


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'Optional numerical dependency')
class KernelTests(unittest.TestCase):
    def test_independent_nibble_order_and_group_affine_mapping(self):
        import numpy as np
        packed = np.array([[0x76543210, 0xfedcba98]], dtype=np.uint32)
        weights = unpack_affine(packed, np.array([[2., -1.]], dtype=np.float32),
                                np.array([[3., 10.]], dtype=np.float32), group_size=8)
        np.testing.assert_array_equal(weights, [[3, 5, 7, 9, 11, 13, 15, 17, 2, 1, 0, -1, -2, -3, -4, -5]])
        with self.assertRaises(ValueError):
            unpack_affine(packed, np.ones((1, 1)), np.ones((1, 1)), 64)

    def test_bounded_safetensors_rows_and_bfloat_decode(self):
        import numpy as np
        header = {'a': {'shape': [3, 2], 'dtype': 'BF16', 'data_offsets': [0, 12]}}
        encoded = json.dumps(header).encode()
        values = np.array([0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0], dtype='<u2').tobytes()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.safetensors'
            path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + values)
            actual_header, offset = read_header(path, 1024)
            rows, record = read_rows(path, actual_header, offset, 'a', 1, 1, 16)
            np.testing.assert_array_equal(rows, [[3., 4.]])
            self.assertEqual(record['bytes_read'], 4)
            for start, count, bound in ((3, 1, 16), (-1, 1, 16), (0, 1, 1), (0, 0, 16)):
                with self.assertRaises(ValueError):
                    read_rows(path, actual_header, offset, 'a', start, count, bound)
            with self.assertRaises(ValueError):
                read_header(path, 1)

    def test_inputs_and_error_flags_are_deterministic(self):
        import numpy as np
        one, four = make_inputs(64, 1, 'bfloat16'), make_inputs(64, 4, 'bfloat16')
        np.testing.assert_array_equal(one[0], four[3])
        self.assertTrue(np.all((one.view(np.uint32) & 0xffff) == 0))
        ref = np.array([[1., -2.]])
        self.assertFalse(error_metrics(ref, ref, 0.02)['flagged'])
        self.assertTrue(error_metrics(ref + 1, ref, 0.02)['flagged'])
        self.assertTrue(error_metrics(ref * float('nan'), ref, 0.02)['flagged'])
        row = {'output': [float('nan'), float('inf'), -float('inf'), 1.], 'flagged': True}
        self.assertEqual(json.loads(json.dumps(json_finite(row), allow_nan=False)),
                         {'output': [None, None, None, 1.], 'flagged': True})
