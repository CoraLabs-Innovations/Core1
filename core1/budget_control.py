"""A two-stage, total-budget-bounded thinking-to-answer controller.

Training-free intervention inspired by s1 section 3.1, not an s1 reproduction.
The second call intentionally re-prefills its prefix; report that extra work.
"""


def reasoning_allowance(total, final_reserve):
    if type(total) is not int or type(final_reserve) is not int or final_reserve < 1 or total <= final_reserve + 1:
        raise ValueError('Require positive final reserve and room for reasoning plus one delimiter')
    return total - final_reserve - 1


def generate_controlled(model, inputs, *, total, final_reserve, closing_id, eos_ids, pad_token_id):
    """Single-example greedy generation; injected delimiter counts toward total."""
    import torch
    limit = reasoning_allowance(total, final_reserve)
    if type(closing_id) is not int or not eos_ids or closing_id in eos_ids:
        raise ValueError('Closing delimiter must be a distinct integer, not a model EOS')
    if set(inputs) - {'input_ids', 'attention_mask'} or inputs['input_ids'].shape[0] != 1:
        raise ValueError('Controller supports one text sequence and an optional attention mask')
    start = inputs['input_ids'].shape[1]
    first = model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                           eos_token_id=list(eos_ids) + [closing_id],
                           use_cache=True, pad_token_id=pad_token_id)
    if not torch.equal(first[:, :start], inputs['input_ids']):
        raise ValueError('Generation altered its input prefix')
    ids = first[0, start:].tolist()
    if len(ids) > limit:
        raise ValueError('Reasoning generation exceeded its allowance')
    info = {'total_cap': total, 'final_reserve': final_reserve, 'reasoning_cap': limit,
            'forced_boundary': False, 'injected_tokens': 0, 'model_calls': 1,
            'prefill_input_tokens': start, 'reasoning_generated_tokens': len(ids),
            'final_generated_tokens': 0}
    # A genuine EOS without a reasoning boundary is invalid output, not a retry.
    if not ids or ids[-1] in eos_ids:
        info['model_generated_tokens'] = len(ids)
        return ids, info
    if ids[-1] != closing_id:
        if closing_id in ids or len(ids) != limit:
            raise ValueError('Unexpected reasoning-stage stop')
        ids.append(closing_id)
        info.update(forced_boundary=True, injected_tokens=1)
    elif ids.count(closing_id) != 1:
        raise ValueError('Ambiguous reasoning delimiter')
    prefix = torch.cat([inputs['input_ids'], inputs['input_ids'].new_tensor([ids])], dim=1)
    next_inputs = {'input_ids': prefix}
    if 'attention_mask' in inputs:
        next_inputs['attention_mask'] = torch.cat([
            inputs['attention_mask'], inputs['attention_mask'].new_ones((1, len(ids)))], dim=1)
    remaining = total - len(ids)
    if remaining < final_reserve:
        raise ValueError('Controller consumed reserved final-answer capacity')
    second = model.generate(**next_inputs, max_new_tokens=remaining, do_sample=False,
                            eos_token_id=list(eos_ids), use_cache=True, pad_token_id=pad_token_id)
    if not torch.equal(second[:, :prefix.shape[1]], prefix):
        raise ValueError('Final generation altered its input prefix')
    answer = second[0, prefix.shape[1]:].tolist()
    if len(answer) > remaining:
        raise ValueError('Final answer exceeded remaining allowance')
    ids.extend(answer)
    info.update(model_calls=2, prefill_input_tokens=start + prefix.shape[1],
                final_generated_tokens=len(answer), model_generated_tokens=len(ids) - info['injected_tokens'])
    return ids, info
