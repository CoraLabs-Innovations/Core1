"""Explicit, testable decoding controls for development-only diagnostics."""

class GeneratedPresencePenalty:
    """Subtract once for tokens already generated, excluding the prompt."""
    def __init__(self, prompt_length, penalty):
        if type(prompt_length) is not int or prompt_length < 0 or not 0 <= penalty <= 2:
            raise ValueError('Invalid presence penalty or prompt length')
        self.prompt_length = prompt_length
        self.penalty = penalty

    def __call__(self, input_ids, scores):
        result = scores.clone()
        for row in range(input_ids.shape[0]):
            ids = input_ids[row, self.prompt_length:].unique()
            result[row, ids] -= self.penalty
        return result


def generation_kwargs(config, prompt_length):
    if not config.get('sampling', False):
        return {'do_sample': False}
    profile = config.get('sampling_profile', 'nonthinking_text')
    if profile not in ('nonthinking_text', 'thinking_text'):
        raise ValueError('Unknown sampling profile')
    if profile == 'thinking_text' and not config.get('enable_thinking'):
        raise ValueError('Thinking sampling requires thinking mode')
    top_p, penalty = (0.95, 1.5) if profile == 'thinking_text' else (1.0, 2.0)
    from transformers import LogitsProcessorList
    return {'do_sample': True, 'temperature': 1.0, 'top_p': top_p, 'top_k': 20,
            'min_p': 0.0, 'repetition_penalty': 1.0,
            'logits_processor': LogitsProcessorList([GeneratedPresencePenalty(prompt_length, penalty)])}
