"""Generated probability bank for experiment 019. Automated checks never grant approval."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random

from .runtime import ROOT, save, sha256, timestamp
from .seed_data import candidates

VERSION = 'probability-019-v1'
BANK_PATH = ROOT / 'data/generated/probability-019.jsonl'
REVIEW_PATH = ROOT / 'data/generated/probability-019-reviews.json'
SUFFIX = ' Answer an exact fraction.'

# Training and validation share these wordings; test wordings and nouns never appear in them.
TRAIN_COUNT = [
    ('A bag holds {n} {fav} and {other} {unfav}. One item is drawn uniformly at random. What is the probability that it is one of the {fav}?', False),
    ('Among {d} equally likely {items}, exactly {n} are {prop}. One is chosen uniformly. What is the probability that it is {prop}?', True),
    ('A box contains {other} {unfav} and {n} {fav}. Pick one item uniformly. Find the probability of picking one of the {fav}.', False),
    ('{n} of {d} equally likely {items} are {prop}. If one is selected at random, what is the chance it is {prop}?', True),
    ('There are {n} {fav} and {other} {unfav} in a jar, all equally likely to be drawn. What is P(drawing one of the {fav})?', False),
    ('A random draw selects one of {d} {items} with equal probability. {n} of them are {prop}. What is the probability that the draw is {prop}?', True),
]
TRAIN_RESIDUAL = [
    'A spinner has exactly three outcomes {A}, {B} and {C} with integer weights totaling {d}. {A} has weight {a} and {B} has weight {b}. Probabilities are proportional to weight. What is P({C})?',
    'Three mutually exclusive, exhaustive outcomes {A}, {B} and {C} have weights summing to {d}. Given weight {a} for {A} and weight {b} for {B}, and probability proportional to weight, find P({C}).',
    'A weighted device lands on {A}, {B} or {C} only. The weights add up to {d}; {A} weighs {a} and {B} weighs {b}. With probability proportional to weight, what is the probability of {C}?',
    '{A} and {B} carry weights {a} and {b}; the only other outcome, {C}, carries the rest of a total weight of {d}. Each outcome occurs with probability equal to its weight over {d}. What is P({C})?',
    'A machine picks exactly one of three categories, {A}, {B} or {C}, with probability proportional to integer weights. Total weight is {d}. {A}: {a}, {B}: {b}. What is the probability of {C}?',
    'Outcomes {A}, {B} and {C} are exhaustive and mutually exclusive. Weights: {A} {a}, {B} {b}, total {d}. Probability is weight divided by total. Find P({C}).',
]
TEST_COUNT = [
    ('A shelf has {n} {fav} and {other} {unfav}. Each is equally likely to be taken. What is the probability that the one taken is among the {fav}?', False),
    ('Every one of {d} {items} is equally likely to be picked, and {n} of them are {prop}. Compute the probability that the pick is {prop}.', True),
    ('From a uniformly shuffled pile of {other} {unfav} and {n} {fav}, the top item is revealed. What is the probability that it is one of the {fav}?', False),
    ('A crate holds {n} {fav} and {other} {unfav}; {x} {extra} are stored in a separate crate and are not part of the draw. One item is drawn uniformly from the first crate. What is the probability that it is one of the {fav}?', False),
]
TEST_RESIDUAL = [
    'A three-way selector chooses {A}, {B} or {C}, which are mutually exclusive and exhaustive, with probability proportional to integer weights. The weights total {d}; {A} has {a} and {B} has {b}. What is the probability of {C}?',
    'Integer weights for the only three possible results {A}, {B} and {C} sum to {d}. {B} has weight {b} and {A} has weight {a}. Under proportional sampling, compute P({C}).',
    'In a weighted draw over exactly three exclusive categories, {A} has weight {a}, {B} has weight {b}, and {C} holds the remaining weight out of {d}. What is the probability of {C} if probability is weight divided by {d}?',
    'A weighted selector has three exhaustive, mutually exclusive outcomes {A}, {B} and {C} with weights totaling {d}. {A} weighs {a} and {B} weighs {b}. A separate, unrelated counter reads {x}. Probabilities are proportional to weight. What is P({C})?',
]
TRAIN_NOUNS = {'pairs': [('red marbles', 'green marbles'), ('striped socks', 'plain socks'), ('winning tickets', 'blank tickets'),
                         ('glass beads', 'wooden beads'), ('copper coins', 'silver coins'), ('blue pens', 'black pens')],
               'properties': [('raffle tickets', 'winning'), ('light bulbs', 'defective'), ('survey forms', 'complete'),
                              ('seeds', 'sprouted'), ('parcels', 'late'), ('files', 'encrypted')],
               'labels': [('A', 'B', 'C'), ('P', 'Q', 'R'), ('U', 'V', 'W'), ('red', 'green', 'blue'),
                          ('low', 'medium', 'high'), ('alpha', 'beta', 'gamma')]}
TEST_NOUNS = {'pairs': [('ripe pears', 'unripe pears'), ('enamel pins', 'metal pins'), ('paper cranes', 'paper boats'), ('amber vials', 'clear vials')],
              'properties': [('lottery entries', 'selected'), ('sensor readings', 'anomalous'), ('job applications', 'shortlisted'), ('library books', 'overdue')],
              'labels': [('north', 'south', 'east'), ('K', 'J', 'H'), ('oak', 'pine', 'elm'), ('Mars', 'Venus', 'Saturn')],
              'extras': ['spare lids', 'empty jars', 'packing slips', 'paper bags']}
COUNTS = {'train': 120, 'validation': 20, 'test': 24}


def excluded_answers():
    """Seed answers and the inspected 018 development answers stay out of the 019 test split."""
    from .single_task import evaluation_cases
    seeds = [row for row in candidates() if row['category'] == 'probability']
    return {Fraction(row['target_response']['answer']) for row in seeds} | {Fraction(row['expected']) for row in evaluation_cases(seeds)}


def unit_probability(weights, index):
    # Independent check: expand integer weights into equally likely units and count.
    units = [owner for owner, weight in enumerate(weights) for _ in range(weight)]
    return Fraction(sum(owner == index for owner in units), len(units))


def pick(rng, low, high, reducible, forbidden, uses, limit):
    while True:
        d = rng.randint(low, high)
        n = rng.randint(1, d - 2)
        value = Fraction(n, d)
        if (math.gcd(n, d) > 1) == reducible and value not in forbidden and uses.get(value, 0) < limit:
            uses[value] = uses.get(value, 0) + 1
            return n, d


def record(split, subtype, index, wording, template, nouns, n, d, rng, total_given=False):
    value = Fraction(n, d)
    ratio = f'{n}/{d}' + (f'={value}' if value.denominator != d else '')
    if subtype == 'count_ratio':
        fav, unfav = nouns['pairs'][rng.randrange(len(nouns['pairs']))]
        items, prop = nouns['properties'][rng.randrange(len(nouns['properties']))]
        x = rng.randint(2, 40)
        extra = nouns.get('extras', [''])[rng.randrange(len(nouns.get('extras', [''])))]
        prompt = template.format(n=n, d=d, other=d - n, fav=fav, unfav=unfav, items=items, prop=prop, x=x, extra=extra)
        if total_given:
            explanation = f'There are {d} equally likely outcomes and {n} are favorable, so the probability is {ratio}.'
        else:
            explanation = f'The total is {n}+{d - n}={d} equally likely outcomes and {n} are favorable, so the probability is {ratio}.'
        weights, specification = [n, d - n], {'kind': subtype, 'numerator': n, 'denominator': d}
    else:
        a = rng.randint(1, d - n - 1)
        b = d - n - a
        A, B, C = nouns['labels'][rng.randrange(len(nouns['labels']))]
        prompt = template.format(A=A, B=B, C=C, a=a, b=b, d=d, x=rng.randint(2, 99))
        explanation = f'The remaining weight for {C} is {d}-{a}-{b}={n}, so P({C})={ratio}.'
        weights, specification = [a, b, n], {'kind': subtype, 'total': d, 'known': [a, b]}
    if unit_probability(weights, 0 if subtype == 'count_ratio' else 2) != value:
        raise ValueError('Independent unit count disagrees with target')
    return {'id': f'probability-019-{split}-{subtype}-{index + 1:03}', 'category': 'probability', 'split': split,
            'subtype': subtype, 'wording': wording, 'reducible': value.denominator != d,
            'prompt': prompt + SUFFIX, 'target_response': {'explanation': explanation, 'answer': str(value)},
            'specification': specification, 'generator_revision': VERSION,
            'source': 'original Cora Labs scenario from the versioned 019 generator',
            'usage_rights': 'original examples; private research; release license undecided'}


def generate():
    """Return deterministic train, validation and test splits with disjoint answer values."""
    rng = random.Random(19019)
    excluded, rows = excluded_answers(), {'train': [], 'validation': [], 'test': []}
    test_values = {}
    for subtype, templates in (('count_ratio', TEST_COUNT), ('residual_weight', TEST_RESIDUAL)):
        for index in range(COUNTS['test']):
            n, d = pick(rng, 11, 39, False, excluded, test_values, 1)
            template = templates[index % 4]
            text, total_given = template if subtype == 'count_ratio' else (template, False)
            rows['test'].append(record('test', subtype, index, index % 4, text, TEST_NOUNS, n, d, rng, total_given))
    train_values = {}
    for split, limit in (('train', 2), ('validation', 1)):
        forbidden = set(test_values) | (set(train_values) if split == 'validation' else set())
        uses = train_values if split == 'train' else {}
        for subtype, templates in (('count_ratio', TRAIN_COUNT), ('residual_weight', TRAIN_RESIDUAL)):
            for index in range(COUNTS[split]):
                # Alternate reducibility by template cycle so every wording gets both kinds.
                n, d = pick(rng, 6, 48, (index // len(templates)) % 2 == 0, forbidden, uses, limit)
                template = templates[index % len(templates)]
                text, total_given = template if subtype == 'count_ratio' else (template, False)
                rows[split].append(record(split, subtype, index, index % len(templates), text, TRAIN_NOUNS, n, d, rng, total_given))
    validate(rows)
    return rows


def validate(rows):
    values = {split: {Fraction(row['target_response']['answer']) for row in items} for split, items in rows.items()}
    if values['test'] & (values['train'] | values['validation']) or values['train'] & values['validation']:
        raise ValueError('Answer values overlap across splits')
    if values['test'] & excluded_answers():
        raise ValueError('Test reuses a seed or 018 development answer')
    prompts = [row['prompt'] for items in rows.values() for row in items]
    if len(prompts) != len(set(prompts)):
        raise ValueError('Duplicate prompt')
    test_text = ' '.join(row['prompt'] for row in rows['test'])
    if any(phrase in test_text for nouns in TRAIN_NOUNS['pairs'] for phrase in nouns):
        raise ValueError('Training nouns leaked into test')
    for row in rows['test']:
        if Fraction(row['target_response']['answer']).denominator != row['specification'].get('denominator', row['specification'].get('total')):
            raise ValueError('Test answers must be irreducible')


def bank_rows(rows=None):
    rows = rows or generate()
    return rows['train'] + rows['validation']


def bank_text(rows=None):
    return ''.join(json.dumps(row) + '\n' for row in bank_rows(rows))


def write_bank():
    content = bank_text()
    if BANK_PATH.exists() and BANK_PATH.read_text() != content:
        raise RuntimeError('Existing 019 bank differs; version a replacement explicitly')
    BANK_PATH.parent.mkdir(parents=True, exist_ok=True)
    BANK_PATH.write_text(content)
    if not REVIEW_PATH.exists():
        save(REVIEW_PATH, {'schema_version': 1, 'reviews': []})
    print(f'{BANK_PATH.relative_to(ROOT)} sha256 {sha256(BANK_PATH)}')


def audit_sample(rows=None):
    """One training record per subtype, wording and reducibility, plus two validation records per subtype."""
    rows = bank_rows(rows)
    rng, sample = random.Random(19), []
    for subtype in ('count_ratio', 'residual_weight'):
        for wording in range(6):
            for reducible in (False, True):
                group = [row for row in rows if row['split'] == 'train' and row['subtype'] == subtype
                         and row['wording'] == wording and row['reducible'] == reducible]
                sample.append(rng.choice(group))
        sample.extend(rng.sample([row for row in rows if row['split'] == 'validation' and row['subtype'] == subtype], 2))
    return sample


def record_review(reviewer, decision, note):
    if decision not in ('accept', 'reject') or not reviewer.strip() or not note.strip():
        raise ValueError('Review requires accept/reject, a reviewer and a note')
    if not BANK_PATH.exists() or BANK_PATH.read_text() != bank_text():
        raise RuntimeError('Write the current bank before review')
    ledger = json.loads(REVIEW_PATH.read_text())
    ledger['reviews'].append({'reviewer': reviewer, 'decision': decision, 'note': note, 'recorded_at': timestamp(),
                              'generator_sha256': sha256(Path(__file__)), 'bank_sha256': sha256(BANK_PATH),
                              'audited_ids': [row['id'] for row in audit_sample()]})
    save(REVIEW_PATH, ledger)


def approved_bank():
    """Return train and validation rows only if the latest human review matches this generator and bank."""
    if not BANK_PATH.exists() or BANK_PATH.read_text() != bank_text():
        raise ValueError('019 bank is missing or differs from the generator')
    reviews = json.loads(REVIEW_PATH.read_text())['reviews'] if REVIEW_PATH.exists() else []
    latest = reviews[-1] if reviews else {}
    if not (latest.get('decision') == 'accept' and latest.get('reviewer', '').strip() and latest.get('note', '').strip()
            and latest.get('generator_sha256') == sha256(Path(__file__)) and latest.get('bank_sha256') == sha256(BANK_PATH)
            and latest.get('audited_ids') == [row['id'] for row in audit_sample()]):
        raise ValueError('019 bank requires a matching recorded human acceptance')
    return [json.loads(line) for line in BANK_PATH.read_text().splitlines()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('write', 'audit-sample', 'review'))
    parser.add_argument('--reviewer')
    parser.add_argument('--decision', choices=('accept', 'reject'))
    parser.add_argument('--note')
    args = parser.parse_args()
    if args.command == 'write':
        write_bank()
    elif args.command == 'audit-sample':
        for row in audit_sample():
            print(json.dumps({key: row[key] for key in ('id', 'prompt', 'target_response')}, indent=2))
    else:
        if not (args.reviewer and args.decision and args.note):
            parser.error('review requires --reviewer, --decision and --note')
        record_review(args.reviewer, args.decision, args.note)
