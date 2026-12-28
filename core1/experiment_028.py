"""Experiment 028: ten rule changes in a row, some undoing earlier ones. Exploratory; it has no pass mark.

Each method starts from the same old answers. After every change a person reviews 30 new random cases, and the method
re-marks every case it still holds. Its own re-marked answers are the "old answers" of the next change, so mistakes
can pile up. Settings are chosen on held-back kinds for the accuracy over all cases, because one change touches few cases.
--from names the experiment whose practice, held-back kinds and test datasets are used.
"""

import argparse
import json
import statistics

import numpy as np

from . import combined_rival, experiment_026 as change
from .runtime import ROOT, save

STEPS, SCORED = 10, 60


def chain(cases, seed):
    """Rules before and after each change, and the cases: stored, 30 reviewed per change, and the scored ones."""
    attempt = 0
    while True:
        rng = np.random.default_rng([seed, attempt])
        attempt += 1
        kinds = [int(kind) for kind in rng.permutation(len(cases.kinds))[:15]]
        teams = 4
        rules = [dict(zip(kinds, (rng.permutation(np.arange(15)) % teams).tolist()))]
        moved = []
        for step in range(STEPS):
            now = dict(rules[-1])
            back = [(kind, before) for kind, before, _ in moved if now[kind] != before]
            if back and rng.random() < 0.3:  # Undo an earlier change.
                kind, team = back[rng.integers(len(back))]
                undo = True
            else:
                kind = int(rng.choice(kinds))
                team, undo = int(rng.choice([team for team in range(teams) if team != now[kind]])), False
            moved.append((kind, now[kind], undo))
            now[kind] = int(team)
            rules.append(now)
        stored, rest = [], []
        for kind in kinds:
            rows = rng.permutation(np.flatnonzero(cases.kind == kind)).tolist()
            stored += rows[:change.STORED]
            rest += rows[change.STORED:]
        rest = [int(row) for row in rng.permutation(rest)]
        if len(rest) >= STEPS * change.REVIEWED + SCORED:
            return {'kinds': kinds, 'teams': teams, 'rules': rules, 'moved': moved, 'stored': [int(row) for row in stored], 'scored': rest[:SCORED],
                    'reviewed': [rest[SCORED + step * change.REVIEWED:SCORED + (step + 1) * change.REVIEWED] for step in range(STEPS)]}


def follow(cases, plan, answer, keep_stored):
    """Accuracy on the scored cases after each change. answer(item) gives the new answers for item['asked']."""
    from sklearn.linear_model import LogisticRegression
    first = [plan['rules'][0][int(cases.kind[row])] for row in plan['stored']]
    desk = LogisticRegression(C=10, max_iter=200).fit(cases.features[plan['stored']], first)
    rows = plan['scored'] + [row for part in plan['reviewed'] for row in part]
    held = {**dict(zip(rows, desk.predict(cases.features[rows]).tolist())), **dict(zip(plan['stored'], first))}
    lines = []
    for step in range(-1, STEPS):
        rule = plan['rules'][step + 1]
        right = lambda row: rule[int(cases.kind[row])]
        if step >= 0:
            reviewed = plan['reviewed'][step]
            later = plan['scored'] + [row for part in plan['reviewed'][step + 1:] for row in part] + (plan['stored'] if keep_stored else [])
            item = {'teams': plan['teams'], 'stored': plan['stored'], 'stored_old': [held[row] for row in plan['stored']], 'reviewed': reviewed,
                    'reviewed_old': [held[row] for row in reviewed], 'reviewed_now': [right(row) for row in reviewed], 'asked': later, 'asked_old': [held[row] for row in later]}
            held.update(zip(later, answer(item)))
        touched = {kind for kind, *_ in plan['moved'][:step + 1]}
        hit = [held[row] == right(row) for row in plan['scored']]
        group = [int(cases.kind[row]) in touched for row in plan['scored']]
        lines.append({'all': 100 * statistics.mean(hit), 'touched': [int(h) for h, g in zip(hit, group) if g], 'untouched': [int(h) for h, g in zip(hit, group) if not g]})
    return lines


CHOSEN = {}  # Settings given on the command line, to see how much the choice matters.


def setting(label):
    """The setting with the best accuracy over all cases on held-back kinds, with one kind in 15 changed as in a chain."""
    if label in CHOSEN:
        return CHOSEN[label]
    held = change.exam('held', 'random')
    tuned = json.loads((change.OUT / 'answers' / f'held-random-{label}.json').read_text())['answers']
    lines = [[{key: change.marks({**item, 'share': 1 / 15}, value) for key, value in line.items()} for item, line in zip(held[name][1], tuned[name])] for name in held]
    return max(lines[0][0], key=lambda key: statistics.mean(statistics.mean(line[key]['plain'] for line in part) for part in lines))


def summary(source, ours='core1-r1'):
    """All saved chains: accuracy after each change, touched and untouched kinds at the end, and Core 1's lead per rival."""
    found = {}
    for path in sorted((ROOT / 'runs/028').glob(f'{source}-*.json'), key=lambda path: int(path.stem.split('-')[-1]) if path.stem.split('-')[-1].isdigit() else 0):
        label = path.stem[len(source) + 1:].split('-massive')[0].split('-dbpedia')[0]
        for name, chains in json.loads(path.read_text()).items():
            found.setdefault(label, {}).setdefault(name, []).extend(chains)
    names, runs = sorted(found[f'{ours}-s1']), [label for label in found if label.startswith(ours)]
    curve = lambda label, name: np.array([[line['all'] for line in chain] for chain in found[label][name]])
    pooled = lambda label, name, key: 100 * statistics.mean(hit for chain in found[label][name] for hit in chain[-1][key])
    result = {}
    for label in found:
        result[label] = {'chains': {name: len(found[label][name]) for name in names}, 'after_each_change': {name: curve(label, name).mean(0).round(1).tolist() for name in names},
                         'start': statistics.mean(curve(label, name)[:, 0].mean() for name in names), 'end': statistics.mean(curve(label, name)[:, -1].mean() for name in names),
                         'average_after_a_change': statistics.mean(curve(label, name)[:, 1:].mean() for name in names),
                         'end_touched': statistics.mean(pooled(label, name, 'touched') for name in names), 'end_untouched': statistics.mean(pooled(label, name, 'untouched') for name in names)}
    core = {name: np.mean([curve(run, name) for run in runs], axis=0) for name in names}
    rng = np.random.default_rng(0)
    for label in found:
        if label in runs:
            continue
        for key, take in {'lead_at_end': lambda table: table[:, -1], 'lead_on_average': lambda table: table[:, 1:].mean(1)}.items():
            gaps = [take(core[name]) - take(curve(label, name)) for name in names]
            drawn = np.mean([gap[rng.integers(0, len(gap), (4000, len(gap)))].mean(1) for gap in gaps], axis=0)
            result[label][key] = [float(np.mean([gap.mean() for gap in gaps])), *np.percentile(drawn, [2.5, 97.5]).tolist()]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', help='simple, or the label of a language model')
    parser.add_argument('--size', choices=change.BASES)
    parser.add_argument('--adapter')
    parser.add_argument('--from', dest='source', default='026')
    parser.add_argument('--data', nargs='+')
    parser.add_argument('--chains', type=int, default=20)
    parser.add_argument('--first', type=int, default=0, help='number of the first chain')
    parser.add_argument('--guess', action='store_true', help='the model first writes down what changed')
    parser.add_argument('--setting', help='use this setting and save under runs/028/sweep')
    args = parser.parse_args()
    folder = 'runs/028'
    if args.setting:
        CHOSEN[args.method], folder = args.setting, f'runs/028/sweep/{args.setting.replace("/", "_")}'
    if args.source == '027':
        from . import experiment_027  # noqa: F401  Switches the datasets, the practice and the folder.
    args.data = args.data or change.FINAL
    if args.method in ('simple', combined_rival.LABEL):
        practised = change.practised_scorer(change.practice_rounds(1200, 90))
    if args.method == combined_rival.LABEL:
        reader, key = change.Reader('12b'), setting(args.method)

        def decide(cases, item):
            lines = [change.biased(reader.ask(cases, item, rule, group=64), item['asked_old'], change.BIAS) for rule in (None, reader.guess(cases, item))]
            return combined_rival.together([*lines, practised(cases, item)], item['asked_old'], change)[key]

        methods = {args.method: decide}
    elif args.method == 'practised-scorer':
        practised = change.practised_scorer(change.practice_rounds(1200, 90))
        methods = {args.method: lambda cases, item: practised(cases, item)[setting(args.method)]}
    elif args.method == 'simple':
        methods = {label: (lambda cases, item, method=method, key=setting(label): method(cases, item)[key])
                   for label, method in {**{name: change.SIMPLE[name] for name in ('nothing', 'nearest-correction', 'old-answer-as-input', 'retrieval')}, 'practised-scorer': practised}.items()}
    else:
        reader, key = change.Reader(args.size, adapter=args.adapter), setting(args.method)
        methods = {args.method: lambda cases, item: change.biased(reader.ask(cases, item, reader.guess(cases, item) if args.guess else None, group=64), item['asked_old'], [float(key)])[str(float(key))]}
    for label, method in methods.items():
        found, target = {}, ROOT / folder / f'{args.source}-{label}-{"-".join(args.data)}-{args.first}.json'
        print(label, 'setting', setting(label), flush=True)
        for name in args.data:
            cases = change.load(name)
            found[name] = []
            for at in range(args.first, args.first + args.chains):
                found[name].append(follow(cases, chain(cases, 3000 + at), lambda item: method(cases, item), args.method in ('simple', 'practised-scorer', combined_rival.LABEL)))
                save(target, found)  # After every chain, so that a server that stops loses at most one.
            print(label, name, [round(statistics.mean(line[step]['all'] for line in found[name]), 1) for step in range(STEPS + 1)], flush=True)


if __name__ == '__main__':
    main()
