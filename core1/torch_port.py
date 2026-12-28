"""Core 1 without MLX: the same 4-bit weights, prompts, adapter and scoring in PyTorch, for Linux and NVIDIA servers.

The stored 4-bit values are expanded to float32, so the frozen base is the one the Mac uses. Arithmetic runs in float32
rather than the Mac's bfloat16, so scores agree closely but not bit for bit.
"""

import json
import math

import torch
from torch import nn
from torch.nn import functional as F


def expand(weight, scales, biases, bits=4):
    """MLX affine quantization: each uint32 packs eight 4-bit codes, lowest bits first, with one scale and bias per 64 codes."""
    codes = weight.to(torch.int64).unsqueeze(-1) >> (torch.arange(32 // bits) * bits) & (2 ** bits - 1)
    codes = codes.reshape(*scales.shape, -1).float()
    return (codes * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)).flatten(-2)


def load_base(path, device):
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    config = json.loads((path / 'config.json').read_text())
    if config['quantization'] != {'group_size': 64, 'bits': 4, 'mode': 'affine'}:
        raise ValueError('Unexpected quantization')
    text = Qwen3_5TextConfig(**config['text_config'])
    text._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = Qwen3_5TextModel(text)
    weights, prefix = {}, 'language_model.model.'
    with safe_open(path / 'model.safetensors', 'pt') as source:
        names = [name for name in source.keys() if name.startswith(prefix)]
        for name in names:
            if name.endswith(('.scales', '.biases')):
                continue
            value, stem = source.get_tensor(name), name.removesuffix('.weight')
            if f'{stem}.scales' in names:
                value = expand(value, source.get_tensor(f'{stem}.scales'), source.get_tensor(f'{stem}.biases'))
            elif 'conv1d' in name:
                value = value.movedim(2, 1)
            elif name.endswith('norm.weight') and '.linear_attn.norm.' not in name:
                value = value.float() - 1  # Transformers stores these norms centred on zero; MLX adds one on conversion.
            weights[name.removeprefix(prefix)] = value.float().contiguous()
    model.load_state_dict(weights, strict=True, assign=True)
    model.rotary_emb = type(model.rotary_emb)(text)
    return model.to(device).eval().requires_grad_(False), AutoTokenizer.from_pretrained(path, local_files_only=True)


class Adapter(nn.Module):
    """mlx-lm's LoRALinear: uniform A, zero B, and a fixed scale that is not divided by the rank."""

    def __init__(self, linear, rank, scale, generator):
        super().__init__()
        self.linear, self.scale = linear, scale
        bound = 1 / math.sqrt(linear.in_features)
        device = linear.weight.device
        self.lora_a = nn.Parameter((torch.rand(linear.in_features, rank, generator=generator) * 2 - 1).mul(bound).to(device))
        self.lora_b = nn.Parameter(torch.zeros(rank, linear.out_features, device=device))

    def forward(self, value):
        return self.linear(value) + self.scale * (value @ self.lora_a @ self.lora_b)


class TorchDecider:
    def __init__(self, path, device='cuda', layers=4, rank=8, keys=('up_proj', 'down_proj'), seed=7):
        self.device = device
        self.model, self.tokenizer = load_base(path, device)
        generator = torch.Generator().manual_seed(seed)
        for layer in self.model.layers[-layers:]:
            for key in keys:
                setattr(layer.mlp, key, Adapter(getattr(layer.mlp, key), rank, 8.0, generator))
        self.split = len(self.model.layers) - layers

    def parameters(self):
        return [value for value in self.model.parameters() if value.requires_grad]

    def through(self, layers, state):
        positions = torch.arange(state.shape[1], device=state.device).view(1, 1, -1).expand(3, state.shape[0], -1)
        rotary = self.model.rotary_emb(state, positions)
        for layer in layers:
            state = layer(state, position_embeddings=rotary, attention_mask=None)
        return state

    def sample(self, prompt, answer):
        from .supervision import render_example
        return render_example(self.tokenizer, [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': answer}], 'decide')

    def frozen(self, prompt, choices):
        """Outputs of the untrained lower layers for every choice. Right padding is safe because all layers are causal."""
        samples = [self.sample(prompt, choice) for choice in choices]
        start = samples[0]['assistant_spans'][0][0]
        assert all(sample['assistant_spans'] == [[start, len(sample['tokens'])]] and sample['tokens'][:start] == samples[0]['tokens'][:start] for sample in samples)
        width = max(len(sample['tokens']) for sample in samples) - 1
        tokens = torch.tensor([(sample['tokens'][:-1] + [0] * width)[:width] for sample in samples], device=self.device)
        with torch.no_grad():
            state = self.through(self.model.layers[:self.split], self.model.embed_tokens(tokens))
        return state, start, [torch.tensor(sample['tokens'][start:], device=self.device) for sample in samples]

    def losses(self, state, start, targets):
        state = self.model.norm(self.through(self.model.layers[self.split:], state)[:, start - 1:])
        logits = F.linear(state, self.model.embed_tokens.weight)
        return [F.cross_entropy(logits[index, :len(target)], target, reduction='none') for index, target in enumerate(targets)]
