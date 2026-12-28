import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, 'PyTorch lives in the comparison environment')
class TorchPortTests(unittest.TestCase):
    def test_expand_reads_low_bits_first(self):
        from core1.torch_port import expand
        codes = torch.arange(128) % 16
        packed = (codes.reshape(2, 8, 8) << (torch.arange(8) * 4)).sum(-1)
        scales, biases = torch.tensor([[0.5], [2.0]]), torch.tensor([[1.0], [-1.0]])
        expected = codes.reshape(2, 64) * scales + biases
        self.assertTrue(torch.equal(expand(packed.to(torch.uint32), scales, biases), expected))

    def test_adapter_starts_as_the_base_layer(self):
        from core1.torch_port import Adapter
        base = torch.nn.Linear(16, 8, bias=False)
        adapter, value = Adapter(base, 4, 8.0, torch.Generator().manual_seed(1)), torch.randn(3, 16)
        self.assertTrue(torch.equal(adapter(value), base(value)))
        self.assertLessEqual(adapter.lora_a.abs().max().item(), 0.25)


if __name__ == '__main__':
    unittest.main()
