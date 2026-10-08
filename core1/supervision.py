"""Token supervision for complete assistant turns, including tool calls."""


def validate_spans(tokens, spans):
    if not tokens or not spans:
        raise ValueError("Training requires tokens and at least one assistant span")
    previous = 1
    for start, end in spans:
        if type(start) is not int or type(end) is not int or not previous <= start < end <= len(tokens):
            raise ValueError("Assistant spans must be ordered, nonempty and inside the sequence")
        previous = end
    return [position - 1 for start, end in spans for position in range(start, end)]


def render_example(tokenizer, messages, identifier):
    """Fail closed if the tokenizer cannot preserve each assistant prefix exactly.

    Spans name target-token positions. A target at position i is predicted by
    logit i-1. Forced assistant headers/thinking prefixes and all tool results
    are context only; generated tool calls, final replies and EOS are targets.
    """
    def encode(items, generation=False):
        return tokenizer.apply_chat_template(items, add_generation_prompt=generation,
                                             enable_thinking=False, return_dict=False)
    tokens = encode(messages)
    spans, turns = [], []
    for index, message in enumerate(messages):
        if message['role'] != 'assistant':
            continue
        prefix = encode(messages[:index], generation=True)
        completed = encode(messages[:index + 1])
        if tokens[:len(prefix)] != prefix or tokens[:len(completed)] != completed:
            raise ValueError(f"Template changed an assistant prefix: {identifier}, turn {index}")
        spans.append([len(prefix), len(completed)])
        turns.append({'message_index': index, 'kind': 'tool_call' if message.get('tool_calls') else 'final_response',
                      'supervised_tokens': len(completed) - len(prefix)})
    validate_spans(tokens, spans)
    return {'id': identifier, 'tokens': tokens, 'assistant_spans': spans, 'supervised_turns': turns,
            'mask_version': 'all-assistant-v1'}
