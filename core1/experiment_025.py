"""Experiment 025: raise Core 1's accuracy with other banks' experience and with several copies' combined answers.

Complaints of up to 5,000 characters. `boa` (screening) has been seen before; `wells` (confirmation) has never been scored.
Needs a graphics card, except for `data` and `tfidf`.
"""

import argparse
import json
import math
import random
import re
import statistics
import time
from unittest import mock

from . import experiment_023 as bigger
from . import experiment_024 as memory
from .decide import metrics
from .experiment_022 import DECISIONS, ORDER, summarize
from .runtime import GIB, ROOT, save, sha256, timestamp

OUT = ROOT / 'runs/025'
DATA = ROOT / 'artifacts/cfpb-025'
LIMIT = 5000
CAP = {'boa': 6000, 'wells': 10000}
OTHERS = {'boa': ('jpm', 'citi'), 'wells': ('boa', 'jpm', 'citi')}  # Banks whose older complaints may be learned first.
OTHER_ROWS = 8000  # Per decision, shared equally between the other banks, most recent first.
SHARE, POOL, AVERAGE, SOFT = 0.5, 2000, 0.5, 0.5
METHODS = {  # Every method keeps experiment 024's blend. `teachers` names the method whose 2B copies are combined.
    'blend': {},
    'others': {'others': True},
    'copies': {'teachers': 'blend'},
    'both': {'others': True, 'teachers': 'others'},
}
TEACHERS = (1, 2, 3)


def same(text):
    return ' '.join(re.sub(r'x{2,}|[^a-z]+', ' ', text.lower()).split())


def load(bank, merge=True):
    data = json.loads((DATA / bank / 'data-all.json').read_text())
    for name, parts in data.items():
        parts['train'] = parts['train'][:CAP.get(bank)]
        if bank == 'boa' and merge:  # Already seen, so it only serves to choose between methods.
            parts['test'] = parts['test'] + parts['dev']
        for items in parts.values():
            for item in items:
                item['choices'] = DECISIONS[name]['choices']
    return data


def others(bank, data):
    """Older complaints of the other banks, without any text that also appears in this bank's held-out parts."""
    held = {same(row['text']) for parts in data.values() for part in ('dev', 'calibration', 'test') for row in parts[part]}
    found = {name: [] for name in ORDER}
    for other in OTHERS[bank]:
        rows = load(other, merge=False)
        for name in ORDER:
            usable = [row for row in rows[name]['train'] if same(row['text']) not in held]
            found[name] += [{**row, 'id': f'{other}-{row["id"]}'} for row in usable[:OTHER_ROWS // len(OTHERS[bank])]]
    return found


def prepared(size):
    """Experiment 024's model, with small batches limited by their length and soft targets for any example."""

    class Core1(memory.Core1):
        def learn(self, steps, targets, batch=16, room={'2b': 7000, '4b': 3400}[size]):
            torch = self.torch
            self.model.train()
            batches = []
            for index, start in enumerate(range(0, len(steps), batch * 16)):
                block = sorted(steps[start:start + batch * 16], key=lambda item: len(self.encode(*item[:2])))
                group = [block[at:at + batch] for at in range(0, len(block), batch)]
                random.Random(f'{self.seed}-{index}').shuffle(group)
                batches += group
            optimizer = torch.optim.AdamW(self.weights, lr=self.rate, weight_decay=0.01)
            warm = max(1, len(batches) // 20)
            plan = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda at: min(1, (at + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1, at / len(batches))))))
            for items in batches:
                for part in split(items, [len(self.encode(*item[:2])) for item in items], room):
                    want = torch.tensor([target(name, row, targets) for name, row, _ in part], device='cuda')
                    loss = -(want * self.forward([item[:2] for item in part]).log_softmax(-1).clamp(min=-1e3)).sum() / len(items)
                    if not math.isfinite(loss.item()):
                        raise ValueError('Nonfinite loss')
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(self.weights, 1.0)
                optimizer.step()
                plan.step()
                optimizer.zero_grad()

    return Core1


def split(items, lengths, room):
    """Consecutive groups whose padded size stays within `room` tokens; a single long item always gets its own group."""
    groups, widest = [], 0
    for item, length in zip(items, lengths):
        if groups and max(widest, length) * (len(groups[-1]) + 1) <= room:
            groups[-1].append(item)
            widest = max(widest, length)
        else:
            groups.append([item])
            widest = length
    return groups


def target(name, row, targets):
    """The label, or half the label and half the copies' combined answer. Always four numbers."""
    label = [float(choice == row['answer']) for choice in row['choices']]
    soft = targets.get((name, row['id']))
    if soft:
        label = [(1 - SOFT) * hard + SOFT * chance for hard, chance in zip(label, soft)]
    return label + [0.0] * (4 - len(label))


def combine(tables):
    """Mean probabilities per example over the copies. tables: one {decision: {id: probabilities}} per copy."""
    return {(name, key): [statistics.mean(column) for column in zip(*(table[name][key] for table in tables))] for name in tables[0] for key in tables[0][name]}


def run(core, data, seed, first, targets, trial, keep=None):
    started, log, seconds = time.perf_counter(), [], {}
    if first:
        steps = [(name, row, False) for name in ORDER for row in first[name]]
        random.Random(f'{seed}-others').shuffle(steps)
        core.learn(steps[:trial], {})
        seconds['others'] = time.perf_counter() - started
        log.append({'stage': 'untrained', 'records': {name: {part: core.score(name, data[name][part][:trial]) for part in ('calibration', 'test')} for name in ORDER}})
        print('others first', {name: round(metrics(item['test'])['accuracy'], 3) for name, item in log[-1]['records'].items()}, round(seconds['others']), 's', flush=True)
    for stage in ORDER:
        before, tick = core.snapshot(), time.perf_counter()
        core.learn(memory.schedule(data, stage, seed, {'share': SHARE, 'pool': POOL})[:trial], targets)
        if first or stage != ORDER[0]:  # The very first adapter holds nothing worth blending unless other banks came first.
            core.restore(before, AVERAGE)
        seconds[stage] = time.perf_counter() - tick
        names = ORDER if stage == ORDER[-1] else (stage,)
        log.append({'stage': stage, 'records': {name: {part: core.score(name, data[name][part][:trial]) for part in ('calibration', 'test')} for name in names}})
        print(stage, {name: round(metrics(item['test'])['accuracy'], 3) for name, item in log[-1]['records'].items()}, round(time.perf_counter() - started), 's', flush=True)
    if keep:
        keep()
    return {'log': log, 'seconds': {'train': seconds, 'total': time.perf_counter() - started}}


def answers(core, data, trial):
    """This copy's probabilities for the bank's own training examples, for `copies` and `both` to learn from."""
    return {name: {row['id']: [math.exp(value) for value in record['scores']] for row, record in zip(data[name]['train'][:trial], core.score(name, data[name]['train'][:trial]))} for name in ORDER}


def run_tfidf(bank):
    """Word counting on this bank alone and with the other banks' rows added; the better on the tuning split is kept per decision."""
    data = load(bank, merge=False)
    extra = others(bank, data)
    alone = bigger.run_tfidf(data)
    pooled = bigger.run_tfidf({name: {**parts, 'train': parts['train'] + extra[name]} for name, parts in data.items()})
    use = {name: max((alone, pooled), key=lambda result: max(result['picked'][name]['dev'].values())) for name in ORDER}
    records = {name: use[name]['log'][-1]['records'][name] for name in ORDER}
    return {'log': [{'stage': name, 'records': {done: records[done] for done in ORDER[:index + 1]}} for index, name in enumerate(ORDER)],
            'picked': {name: {'other_banks': use[name] is pooled, 'alone': alone['picked'][name], 'pooled': pooled['picked'][name]} for name in ORDER},
            'alone': summarize(alone['log'])['accuracy'], 'pooled': summarize(pooled['log'])['accuracy']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('data', 'tfidf', *METHODS))
    parser.add_argument('--bank', choices=('boa', 'jpm', 'citi', 'wells'), required=True)
    parser.add_argument('--size', choices=('2b', '4b'), default='2b')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--rate', type=float, default=3e-4)
    parser.add_argument('--source')
    parser.add_argument('--trial', type=int)
    args = parser.parse_args()
    if args.method == 'data':
        with mock.patch.object(bigger, 'DATA', DATA / args.bank), mock.patch.object(bigger, 'LIMIT', LIMIT):
            bigger.prepare(args.source)
        raise SystemExit
    area = OUT / ('trial' if args.trial else 'results')
    title = lambda method, size, seed: f'{args.bank}-{method}-{size}-s{seed}'
    label = f'{args.bank}-tfidf-s{args.seed}' if args.method == 'tfidf' else title(args.method, args.size, args.seed)
    extra = {}
    if args.method == 'tfidf':
        result = run_tfidf(args.bank)
    else:
        method, data = METHODS[args.method], load(args.bank)
        targets = combine([json.loads((area.parent / 'answers' / area.name / f'{title(method["teachers"], "2b", seed)}.json').read_text()) for seed in TEACHERS]) if 'teachers' in method else {}
        core = prepared(args.size)(args.size, args.seed, args.rate)
        keep = (lambda: core.model.save_pretrained(OUT / 'adapters' / label)) if args.bank == 'wells' and not args.trial else None
        result = run(core, data, args.seed, others(args.bank, data) if method.get('others') else None, targets, args.trial, keep)
        extra = {'peak_gib': core.torch.cuda.max_memory_allocated() / GIB, 'soft_targets': len(targets)}
    result = {'bank': args.bank, 'method': args.method, 'size': args.size, 'seed': args.seed, 'rate': args.rate, 'trial': args.trial, 'recorded_at': timestamp(), 'source_sha256': sha256(__file__),
              'data_sha256': {bank: sha256(DATA / bank / 'data-all.json') for bank in (args.bank, *OTHERS[args.bank])}, 'config_sha256': sha256(ROOT / 'configs/experiment-025.json'), **result, **extra}
    result['summary'] = summarize(result['log'])
    save(area / f'{label}.json', result)
    print(json.dumps({'run': label, 'accuracy': result['summary']['accuracy'], 'forgetting': result['summary']['forgetting'], 'peak': extra.get('peak_gib'), 'seconds': result.get('seconds')}), flush=True)
    if args.size == '2b' and args.method in ('blend', 'others') and args.seed in TEACHERS:  # After the result is safe on disk.
        save(area.parent / 'answers' / area.name / f'{label}.json', answers(core, data, args.trial))
