"""Evidence sufficiency for future learning decisions, separate from historical gates."""


def retention_readiness(rows, cases):
    retention = [case for case in cases if case['split'] == 'retention']
    expected = {case['id']: case for case in retention}
    relevant = [row for row in rows if row['id'] in expected]
    ids = [row['id'] for row in relevant]
    complete = len(ids) == len(expected) and len(set(ids)) == len(ids) and bool(expected)
    if not complete:
        return {'evaluable': False, 'reason': 'Incomplete or duplicated retention responses'}
    correct = sum(bool(row['grade']['correct']) for row in relevant)
    families = {family: sum(bool(row['grade']['correct']) for row in relevant if expected[row['id']]['family'] == family)
                for family in sorted({case['family'] for case in retention})}
    threshold = (len(expected) + 1) // 2
    evaluable = correct >= threshold and all(value > 0 for value in families.values())
    return {'evaluable': evaluable, 'correct': correct, 'total': len(expected), 'minimum_correct': threshold,
            'family_correct': families, 'reason': None if evaluable else 'Retention control is at or near the score floor'}
