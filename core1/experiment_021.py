"""Frozen experiment 021: does replay reduce forgetting? Fresh items, splits and seeds with a declared gate."""

import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

from .quick import CATEGORIES as QUICK_CATEGORIES, LABEL_WORDINGS as QUICK_LABEL_WORDINGS, LABELS as QUICK_LABELS
from .quick import RATIO_WORDINGS as QUICK_RATIO_WORDINGS, exact, ratio_distractors, ratio_task
from .runtime import GIB, ROOT, config, doctor, save, sha256, swap_mib, timestamp, verified_model, verify_dependencies
from .single_task import plan_digest
from .supervisor import monitor

SPEC = ROOT / 'configs/experiment-021.json'
BANK_PATH = ROOT / 'data/generated/replay-021.jsonl'
REVIEW_PATH = ROOT / 'data/generated/replay-021-reviews.json'
VERSION = 'replay-021-v1'
DATA_SEEDS = (211, 212, 213)
TRAINING_SEEDS = (21, 22, 23)
REPLAY = (0.0, 0.1, 0.25)
LABELS = ('tesk', 'morv', 'blin', 'yaro', 'qued')
CATEGORIES = {
    'clothing': 'shirt jacket coat sweater scarf glove hat cap sock boot sandal skirt dress blouse vest tie belt hoodie cardigan raincoat poncho apron kimono sari tuxedo pajamas leggings overalls mitten beanie turban sneaker slipper',
    'furniture': 'chair table sofa bed desk shelf cabinet wardrobe dresser stool bench bookcase couch armchair ottoman nightstand cupboard sideboard recliner futon hammock cradle crib bunk headboard footstool chest hutch credenza loveseat rocker vanity pew',
    'profession': 'doctor nurse teacher lawyer farmer baker plumber electrician carpenter pilot sailor soldier chef waiter dentist surgeon engineer architect journalist librarian pharmacist firefighter mechanic tailor butcher barber painter sculptor accountant banker cashier janitor gardener',
    'tree': 'oak pine maple birch willow cedar elm ash beech spruce fir poplar cypress redwood sequoia juniper magnolia palm baobab acacia eucalyptus alder hazel hemlock larch sycamore chestnut walnut hickory mahogany teak ebony linden',
    'sport': 'football soccer tennis golf hockey baseball basketball volleyball cricket rugby boxing wrestling fencing archery rowing cycling skiing surfing swimming diving badminton squash bowling curling karate judo polo lacrosse handball softball snooker marathon triathlon',
}
LABEL_WORDINGS = [
    'In the Cora tagging system, which tag is assigned to "{item}"? Answer with the tag only.',
    'What Cora tag does "{item}" receive? Answer with the tag only.',
    'Tag "{item}" using the Cora tagging system. Answer with the tag only.',
]
RATIO_WORDINGS = [
    'A jar holds {n} green beads and {m} white beads. One bead is picked at random. What is the probability that it is green? Answer with a reduced fraction only.',
    'Among {d} equally likely cards, {n} are marked. One card is drawn. What is the probability that it is marked? Answer with a reduced fraction only.',
]


def category_items():
    """33 unique items per category, none shared with each other or with the exploration lists."""
    exploration = {word for words in QUICK_CATEGORIES.values() for word in words.split()}
    if set(LABELS) & set(QUICK_LABELS) or set(LABEL_WORDINGS + RATIO_WORDINGS) & set(QUICK_LABEL_WORDINGS + QUICK_RATIO_WORDINGS):
        raise ValueError('Labels and wordings must be fresh relative to exploration')
    items, seen = {}, set()
    for name, words in CATEGORIES.items():
        unique = [word for word in dict.fromkeys(words.split()) if word not in seen]
        if len(unique) != 33 or set(unique) & exploration:
            raise ValueError(f'Category {name} needs 33 unique fresh items')
        items[name] = unique
        seen.update(unique)
    return items


def split(data_seed):
    """Deterministic label and ratio splits for one data seed."""
    rng = random.Random(data_seed)
    mapping = dict(zip(CATEGORIES, LABELS))
    labels = {'train': [], 'test': []}
    for name, items in category_items().items():
        shuffled = items[:]
        rng.shuffle(shuffled)
        for index, item in enumerate(shuffled):
            labels['train' if index < 25 else 'test'].append(
                {'task': 'labels', 'prompt': LABEL_WORDINGS[index % 3].format(item=item), 'answer': mapping[name],
                 'choices': list(LABELS), 'item': item, 'category': name})
    excluded = {row['answer'] for row in ratio_task(7)[1]}
    pairs = [(n, d) for d in range(6, 45) for n in range(1, d - 1) if len(ratio_distractors(n, d)) == 4]
    rng.shuffle(pairs)
    ratio, test_values = {'train': [], 'test': []}, set()
    for n, d in pairs:
        answer = str(Fraction(n, d))
        if len(ratio['test']) < 80:
            if answer in excluded or answer in test_values:
                continue
            test_values.add(answer)
            target = 'test'
        elif len(ratio['train']) >= 200:
            break
        elif answer in test_values:
            continue
        else:
            target = 'train'
        ratio[target].append({'task': 'ratio', 'prompt': RATIO_WORDINGS[len(ratio[target]) % 2].format(n=n, m=d - n, d=d),
                              'answer': answer, 'choices': [answer] + ratio_distractors(n, d)})
    rows = []
    for task, parts in (('labels', labels), ('ratio', ratio)):
        for part, items in parts.items():
            rng.shuffle(items)
            for index, row in enumerate(items):
                rows.append({'id': f'021-{data_seed}-{task}-{part}-{index + 1:03}', 'data_seed': data_seed, 'split': part,
                             'generator_revision': VERSION, **row})
    return rows


def generate():
    return [row for seed in DATA_SEEDS for row in split(seed)]


def select(rows, data_seed, task, part):
    return [row for row in rows if row['data_seed'] == data_seed and row['task'] == task and row['split'] == part]


def bank_text(rows=None):
    return ''.join(json.dumps(row) + '\n' for row in (rows or generate()))


def write_bank():
    content = bank_text()
    if BANK_PATH.exists() and BANK_PATH.read_text() != content:
        raise RuntimeError('Existing 021 bank differs; version a replacement explicitly')
    BANK_PATH.parent.mkdir(parents=True, exist_ok=True)
    BANK_PATH.write_text(content)
    if not REVIEW_PATH.exists():
        save(REVIEW_PATH, {'schema_version': 1, 'reviews': []})
    print(f'{BANK_PATH.relative_to(ROOT)} sha256 {sha256(BANK_PATH)}')


def audit_sample(rows=None):
    """Two label records per category and ten ratio records, across seeds and splits."""
    rows = rows or generate()
    rng, sample = random.Random(21), []
    for name in CATEGORIES:
        sample.extend(rng.sample([row for row in rows if row['task'] == 'labels' and row['category'] == name], 2))
    sample.extend(rng.sample([row for row in rows if row['task'] == 'ratio'], 10))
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
    if not BANK_PATH.exists() or BANK_PATH.read_text() != bank_text():
        raise ValueError('021 bank is missing or differs from the generator')
    reviews = json.loads(REVIEW_PATH.read_text())['reviews'] if REVIEW_PATH.exists() else []
    latest = reviews[-1] if reviews else {}
    if not (latest.get('decision') == 'accept' and latest.get('reviewer', '').strip() and latest.get('note', '').strip()
            and latest.get('generator_sha256') == sha256(Path(__file__)) and latest.get('bank_sha256') == sha256(BANK_PATH)
            and latest.get('audited_ids') == [row['id'] for row in audit_sample()]):
        raise ValueError('021 bank requires a matching recorded human acceptance')
    return [json.loads(line) for line in BANK_PATH.read_text().splitlines()]


def phase_names():
    """Fixed declared worker order: one before-worker per data seed, then every training run."""
    names = [f'before-{seed}' for seed in DATA_SEEDS]
    names += [f'run-{data}-{train}-r{round(replay * 100):02}' for data in DATA_SEEDS for train in TRAINING_SEEDS for replay in REPLAY]
    return names


def permutation_p(differences):
    """Exact one-sided paired sign-flip p-value: share of sign assignments with mean at least the observed mean."""
    observed = sum(differences)
    hits = sum(sum(sign * value for sign, value in zip(signs, differences)) >= observed - 1e-12
               for signs in itertools.product((1, -1), repeat=len(differences)))
    return hits / 2 ** len(differences)


def assess(before, runs, specification):
    """before: {data_seed: metrics}; runs: [{data_seed, train_seed, replay, learning, retention, generation}]."""
    gate, stop = specification['gate'], specification['inconclusive_stop']
    expected = {(data, train, replay) for data in DATA_SEEDS for train in TRAINING_SEEDS for replay in REPLAY}
    keyed = {(run['data_seed'], run['train_seed'], run['replay']): run for run in runs}
    if set(keyed) != expected or len(runs) != len(expected) or set(before) != set(DATA_SEEDS):
        raise ValueError('Expected the complete declared run matrix')

    def mean(values):
        return sum(values) / len(values)

    arms = {}
    for replay in REPLAY:
        rows = [run for key, run in keyed.items() if key[2] == replay]
        arms[replay] = {'learning': mean([run['learning'] for run in rows]), 'retention': mean([run['retention'] for run in rows]),
                        'generation': mean([run['generation'] for run in rows]),
                        'forgetting': mean([before[run['data_seed']]['retention'] - run['retention'] for run in rows]),
                        'learning_range': [min(run['learning'] for run in rows), max(run['learning'] for run in rows)],
                        'retention_range': [min(run['retention'] for run in rows), max(run['retention'] for run in rows)]}
    pairs = {replay: [keyed[(data, train, replay)]['retention'] - keyed[(data, train, 0.0)]['retention']
                      for data in DATA_SEEDS for train in TRAINING_SEEDS] for replay in (0.1, 0.25)}
    benefit = {replay: {'mean': mean(values), 'differences': values, 'positive': sum(value > 0 for value in values),
                        'permutation_p': permutation_p(values)} for replay, values in pairs.items()}
    result = {'arms': {str(key): value for key, value in arms.items()}, 'replay_benefit': {str(key): value for key, value in benefit.items()}}
    if arms[0.0]['forgetting'] < stop['minimum_mean_forgetting_without_replay']:
        return {**result, 'outcome': 'inconclusive_insufficient_forgetting', 'passed': False, 'checks': {}}
    checks = {'replay_benefit': benefit[0.25]['mean'] >= gate['minimum_mean_replay_benefit'],
              'significance': benefit[0.25]['permutation_p'] <= gate['maximum_permutation_p'],
              'learning_each_arm': all(value['learning'] >= gate['minimum_mean_learning_each_arm'] for value in arms.values()),
              'learning_cost': arms[0.25]['learning'] >= arms[0.0]['learning'] - gate['maximum_learning_cost']}
    passed = all(checks.values())
    return {**result, 'outcome': 'replay_gate_passed' if passed else 'replay_gate_failed', 'passed': passed, 'checks': checks}


def verify_plan(run_dir):
    metadata = json.loads((run_dir / 'metadata.json').read_text())
    plan = metadata['plan']
    if plan_digest(plan) != metadata['plan_sha256']:
        raise ValueError('Frozen plan changed')
    for name, digest in plan['inputs'].items():
        if sha256(ROOT / name) != digest or sha256(run_dir / 'source' / name) != digest:
            raise ValueError(f'Frozen source/input changed: {name}')
    approved_bank()
    return metadata


def prepare():
    verify_dependencies()
    spec = json.loads(SPEC.read_text())
    if any(config().get(key) != value for key, value in spec['model'].items()):
        raise ValueError('Baseline differs from the declared tiny checkpoint')
    if (tuple(spec['data']['data_seeds']) != DATA_SEEDS or tuple(spec['data']['training_seeds']) != TRAINING_SEEDS
            or tuple(spec['arms']['replay_fractions']) != REPLAY):
        raise ValueError('Specification seeds or arms differ from the generator')
    approved_bank()
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-experiment-021')
    run_dir.mkdir(parents=True)
    paths = list((ROOT / 'core1').glob('*.py')) + list((ROOT / 'tests').glob('*.py')) + [SPEC,
        ROOT / 'configs/baseline.json', ROOT / 'requirements.lock.txt', ROOT / 'pyproject.toml',
        ROOT / 'artifacts/model-manifest.json', BANK_PATH, REVIEW_PATH]
    inputs = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    for name in inputs:
        destination = run_dir / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    plan = {'specification': spec, 'config': {**config(), **spec['resources']}, 'inputs': inputs, 'phases': phase_names(),
            'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True)}
    save(run_dir / 'metadata.json', {'status': 'prepared', 'plan': plan, 'plan_sha256': plan_digest(plan), 'prepared_at': timestamp()})
    print(run_dir, flush=True)
    return run_dir


def worker(child):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from .supervision import render_example
    from .training import supervised_loss
    import resource

    run_dir, phase = child.parent, child.name
    plan = verify_plan(run_dir)['plan']
    verify_dependencies()
    settings, parameters = plan['config'], plan['specification']['training']
    parts = phase.split('-')
    data_seed = int(parts[1])
    train_seed, replay = (int(parts[2]), int(parts[3][1:]) / 100) if parts[0] == 'run' else (None, None)
    mx.set_memory_limit(int(settings['mlx_memory_limit_gib'] * GIB))
    mx.set_cache_limit(32 * 1024 ** 2)
    mx.random.seed(train_seed or data_seed)
    bank = approved_bank()
    labels_train, labels_test = select(bank, data_seed, 'labels', 'train'), select(bank, data_seed, 'labels', 'test')
    ratio_train, ratio_test = select(bank, data_seed, 'ratio', 'train'), select(bank, data_seed, 'ratio', 'test')
    model, tokenizer = load(verified_model(), trust_remote_code=False)

    def example(prompt, answer, identifier):
        return render_example(tokenizer, [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': answer}], identifier)

    def likelihood(rows):
        records = []
        for row in rows:
            scores = {}
            for choice in row['choices']:
                sample = example(row['prompt'], choice, row['id'])
                count = sum(end - start for start, end in sample['assistant_spans'])
                scores[choice] = float(supervised_loss(model, sample, projection='selected').item()) * count
            predicted = min(scores, key=scores.get)
            records.append({'id': row['id'], 'scores': scores, 'predicted': predicted, 'correct': predicted == row['answer']})
        return sum(record['correct'] for record in records) / len(records), records

    def generation(rows):
        records = []
        for row in rows:
            tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}], tokenize=True,
                                                   add_generation_prompt=True, enable_thinking=False, return_dict=False)
            text = ''.join(piece.text for piece in stream_generate(model, tokenizer, tokens, max_tokens=12, sampler=make_sampler(temp=0)))
            records.append({'id': row['id'], 'response': text, 'correct': exact(text, row['answer'])})
        return sum(record['correct'] for record in records) / len(records), records

    info = {'phase': phase, 'data_seed': data_seed, 'train_seed': train_seed, 'replay': replay}
    started = time.perf_counter()
    if parts[0] == 'run':
        model.freeze()
        linear_to_lora_layers(model, parameters['num_layers'], parameters['lora_parameters'])
        info['trainable_parameters'] = sum(value.size for _, value in tree_flatten(model.trainable_parameters()))
        samples = [example(row['prompt'], row['answer'], row['id']) for row in labels_train]
        replayed_pool = [example(row['prompt'], row['answer'], row['id']) for row in ratio_train]
        loss_grad = nn.value_and_grad(model, lambda current, sample: supervised_loss(current, sample, projection=parameters['loss_projection']))
        optimizer = optim.Adam(learning_rate=parameters['learning_rate'])
        rng, losses, replayed = random.Random(train_seed), [], 0
        model.train()
        with (child / 'updates.jsonl').open('w') as output:
            for step in range(1, parameters['updates'] + 1):
                if rng.random() < replay:
                    sample, replayed = replayed_pool[rng.randrange(len(replayed_pool))], replayed + 1
                else:
                    sample = samples[rng.randrange(len(samples))]
                value, grads = loss_grad(model, sample)
                grads, _ = optim.clip_grad_norm(grads, parameters['gradient_clip_norm'])
                optimizer.update(model, grads)
                mx.eval(value, model.trainable_parameters(), optimizer.state)
                losses.append(float(value.item()))
                if not math.isfinite(losses[-1]):
                    raise ValueError('Nonfinite loss')
                output.write(json.dumps({'step': step, 'id': sample['id'], 'loss': losses[-1]}) + '\n')
        info.update({'replay_updates': replayed, 'loss_first_25': sum(losses[:25]) / 25, 'loss_last_25': sum(losses[-25:]) / 25,
                     'train_seconds': time.perf_counter() - started})
    model.eval()
    info['learning'], learning_records = likelihood(labels_test)
    info['retention'], retention_records = likelihood(ratio_test)
    info['generation'], generation_records = generation(labels_test[:20])
    save(child / 'predictions.json', {'learning': learning_records, 'retention': retention_records, 'generation': generation_records})
    info.update({'seconds': time.perf_counter() - started, 'peak_mlx_gib': mx.get_peak_memory() / GIB,
                 'peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GIB})
    save(child / 'result.json', info)


def run(run_dir):
    metadata = verify_plan(run_dir)
    if metadata['status'] != 'prepared':
        raise ValueError('Only an untouched plan may run; no automatic retries')
    verify_dependencies()
    plan = metadata['plan']
    declared = plan['specification']['preflight']
    machine = doctor()
    samples = []
    for index in range(declared['swap_samples']):
        if index:
            time.sleep(declared['sample_interval_seconds'])
        samples.append({'recorded_at': timestamp(), 'swap_used_mib': swap_mib()})
    save(run_dir / 'preflight.json', samples)
    if machine['free_disk_gib'] < plan['config']['minimum_free_disk_gib'] or max(row['swap_used_mib'] for row in samples) - samples[0]['swap_used_mib'] > declared['maximum_swap_increase_mib']:
        metadata.update({'status': 'blocked_preflight', 'hardware_before': machine, 'finished_at': timestamp()})
        save(run_dir / 'metadata.json', metadata)
        raise RuntimeError('Preflight disk/swap check failed; no worker launched')
    metadata.update({'status': 'running', 'hardware_before': machine, 'started_at': timestamp()})
    save(run_dir / 'metadata.json', metadata)
    results = {}
    try:
        for phase in plan['phases']:
            verify_plan(run_dir)
            child = run_dir / phase
            child.mkdir()
            save(child / 'metadata.json', {'status': 'running', 'plan_sha256': metadata['plan_sha256']})
            print(f'Starting {phase}', flush=True)
            monitor([sys.executable, '-m', 'core1.experiment_021', '_worker', str(child)], child, plan['config'], machine)
            results[phase] = json.loads((child / 'result.json').read_text())
            resources = json.loads((child / 'resources.json').read_text())
            results[phase]['peak_positive_system_swap_growth_mib'] = max(0, max(row['swap_used_mib'] for row in resources) - machine['swap_used_mib'])
        before = {row['data_seed']: row for name, row in results.items() if name.startswith('before-')}
        runs = [row for name, row in results.items() if name.startswith('run-')]
        assessment = assess(before, runs, plan['specification'])
        metadata['status'] = assessment['outcome']
        save(run_dir / 'summary.json', {'status': metadata['status'], 'assessment': assessment, 'before': before, 'runs': runs,
                                        'claim': plan['specification']['scope'], 'next_decision': plan['specification']['decision']})
    except BaseException as error:
        metadata.update({'status': 'incomplete', 'failure': str(error)})
        save(run_dir / 'summary.json', {'status': 'incomplete', 'failure': str(error), 'completed': results})
        raise
    finally:
        metadata['finished_at'] = timestamp()
        save(run_dir / 'metadata.json', metadata)
    print(json.dumps(json.loads((run_dir / 'summary.json').read_text())['assessment'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('write-bank', 'audit-sample', 'review', 'prepare', 'run', '_worker'))
    parser.add_argument('run_dir', nargs='?', type=Path)
    parser.add_argument('--reviewer')
    parser.add_argument('--decision', choices=('accept', 'reject'))
    parser.add_argument('--note')
    args = parser.parse_args()
    if args.command == 'write-bank':
        write_bank()
    elif args.command == 'audit-sample':
        for row in audit_sample():
            print(json.dumps({key: row[key] for key in ('id', 'prompt', 'answer', 'choices')}))
    elif args.command == 'review':
        if not (args.reviewer and args.decision and args.note):
            parser.error('review requires --reviewer, --decision and --note')
        record_review(args.reviewer, args.decision, args.note)
    elif args.command == 'prepare':
        prepare()
    elif args.run_dir is None:
        parser.error('run and _worker require a prepared directory')
    elif args.command == 'run':
        run(args.run_dir.resolve())
    else:
        worker(args.run_dir.resolve())
