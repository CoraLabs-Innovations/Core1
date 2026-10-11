"""Backend-neutral trajectory supervision implemented with PyTorch/PEFT.

These primitives never select or approve data, nor launch training implicitly.
"""
from pathlib import Path

from .supervision import validate_spans


def supervised_loss(model, sample):
    import torch
    import torch.nn.functional as F
    positions = validate_spans(sample['tokens'], sample['assistant_spans'])
    device = next(model.parameters()).device
    tokens = torch.tensor([sample['tokens']], dtype=torch.long, device=device)
    logits = model(input_ids=tokens[:, :-1], use_cache=False).logits
    # A target at token i is predicted by logit i-1; mask tool/user context.
    selected = torch.tensor(positions, dtype=torch.long, device=device)
    return F.cross_entropy(logits[0].index_select(0, selected).float(),
                           tokens[0, 1:].index_select(0, selected))


def add_adapter(model, target_modules, rank=2, alpha=4):
    from peft import LoraConfig, get_peft_model
    if not target_modules or rank < 1 or alpha < 1:
        raise ValueError('Explicit valid adapter targets, rank and alpha required')
    result = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha,
                            lora_dropout=0., target_modules=target_modules,
                            bias='none', task_type='CAUSAL_LM'))
    if not any(p.requires_grad for p in result.parameters()):
        raise RuntimeError('No trainable adapter parameters')
    return result


def save_adapter(model, destination):
    destination = Path(destination)
    # Refuse even an empty existing directory: no silent checkpoint overwrites.
    destination.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(destination, safe_serialization=True)
    if not (destination / 'adapter_model.safetensors').is_file():
        raise RuntimeError('Adapter save produced no safe tensor checkpoint')
