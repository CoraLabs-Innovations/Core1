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
    from transformers import LogitsProcessorList
    return {'do_sample': True, 'temperature': 1.0, 'top_p': 1.0, 'top_k': 20,
            'min_p': 0.0, 'repetition_penalty': 1.0,
            'logits_processor': LogitsProcessorList([GeneratedPresencePenalty(prompt_length, 2.0)])}
