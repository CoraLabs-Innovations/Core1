"""Strict response parsing and completion-aware scoring."""

import json


def strict_json(text):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    def invalid_constant(value):
        raise ValueError(f'Non-JSON numeric constant: {value}')
    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=invalid_constant)


def grade_generation(text, record, finish_reason, response_format='json'):
    complete = finish_reason == 'stop'
    if response_format == 'answer_only':
        if record['answer_kind'] == 'actions':
            raise ValueError('Bare-answer grading cannot execute action plans')
        # Exact whole-response scoring: no extraction from reasoning or prose.
        from .data import grade
        result = grade(json.dumps({'answer': text.strip(), 'explanation': 'Not requested in this protocol.'}), record)
        result['explanation_review'] = 'not requested'
    elif response_format != 'json':
        raise ValueError('Unknown response format')
    elif record['answer_kind'] == 'actions':
        from .evaluation_data import grade_case
        result = grade_case(text, record, execute=complete)
    else:
        from .data import grade
        result = grade(text, record)
    result['generation_complete'] = complete
    result['correct'] = result['correct'] and complete
    return result
