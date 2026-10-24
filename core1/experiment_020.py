"""Frozen experiment 020: self-training on the base's own verified reasoning at a fixed 512-token budget."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time

from .experiment_019 import mcnemar, should_stop
from .probability_bank import BANK_PATH, REVIEW_PATH as BANK_REVIEW_PATH, approved_bank, excluded_answers, generate, pick, record
from .responses import strict_json
from .runtime import GIB, ROOT, config, doctor, save, sha256, swap_mib, timestamp, verified_model, verify_dependencies
from .seed_data import training_sample
from .single_task import RATIONAL, grade as strict_grade, model_parameter_counts, plan_digest
from .supervision import render_example
from .supervisor import monitor

SPEC = ROOT / 'configs/experiment-020.json'
LEDGER = ROOT / 'data/generated/experiment-020-reviews.json'
VERSION = 'self-020-v1'
SUBTYPES = ('count_ratio', 'residual_weight')
HARVEST_CHUNKS = 5

# Test-only wordings and nouns, distinct from the 019 training and test sets.
TEST_COUNT = [
    ('A basket contains {n} {fav} and {other} {unfav}. One is removed uniformly at random. What is the probability that it is one of the {fav}?', False),
    ('{d} {items} are equally likely to be chosen, and {n} of them are {prop}. What is the probability that the chosen one is {prop}?', True),
    ('A drawer is stocked with {other} {unfav} and {n} {fav}. Reaching in, you take one at random with equal chances. How likely is it to be one of the {fav}?', False),
    ('A tin holds {n} {fav} and {other} {unfav}. A second tin holds {x} {extra}, which are not involved. One item is taken uniformly from the first tin. What is the probability that it is one of the {fav}?', False),
]
TEST_RESIDUAL = [
    'A random event has exactly three possible results, {A}, {B} and {C}, chosen with probability proportional to integer weights that total {d}. {A} has weight {a} and {B} has weight {b}. What is P({C})?',
    'Weights for the three exclusive and exhaustive outcomes {A}, {B} and {C} add to {d}. The weight of {A} is {a} and the weight of {B} is {b}. Selection is proportional to weight. Find the probability of {C}.',
    'Only {A}, {B} and {C} can occur, and each occurs with probability equal to its integer weight divided by {d}, the total weight. {A} and {B} have weights {a} and {b}. What is the probability of {C}?',
    'Three mutually exclusive outcomes {A}, {B} and {C} cover every possibility and have weights summing to {d}. {A} weighs {a}, {B} weighs {b}, and an unrelated display shows {x}. With probability proportional to weight, what is P({C})?',
]
TEST_NOUNS = {'pairs': [('lemon drops', 'mint drops'), ('brass keys', 'steel keys'), ('felt patches', 'cotton patches'), ('cedar blocks', 'maple blocks')],
              'properties': [('shipping crates', 'damaged'), ('test tubes', 'sealed'), ('voting ballots', 'spoiled'), ('solar panels', 'faulty')],
              'labels': [('west', 'centre', 'coast'), ('F', 'G', 'T'), ('ruby', 'jade', 'onyx'), ('Iris', 'Lark', 'Wren')],
              'extras': ['rubber bands', 'spare batteries', 'paper clips', 'cotton swabs']}


def trailing_json(text):
    """The final JSON object a response ends with (bare or fenced), or None. Earlier objects and prose are ignored."""
    text = text.strip()
    if text.endswith('```'):
        opening = text.rfind('```', 0, len(text) - 3)
        if opening < 0:
            return None
        body = text[opening + 3:-3]
        label, newline, rest = body.partition('\n')
        if newline and label.strip() in ('', 'json'):
            body = rest
        elif not label.lstrip().startswith('{'):
            return None
        candidates = [body.strip()]
    elif text.endswith('}'):
        candidates = [text[index:] for index in range(len(text) - 1, -1, -1) if text[index] == '{']
    else:
        return None
    for candidate in candidates:
        try:
            parsed = strict_json(candidate)
        except (ValueError, TypeError):
            continue
        return parsed if isinstance(parsed, dict) else None
    return None


def trailing_value(text):
    parsed = trailing_json(text)
    answer = parsed.get('answer') if parsed else None
    if not isinstance(answer, str) or not RATIONAL.fullmatch(answer.strip()):
        return None
    try:
        return Fraction(answer.strip())
    except (ValueError, ZeroDivisionError):
        return None


def grade(text, expected, finish_reason='stop'):
    complete = finish_reason == 'stop'
    value = trailing_value(text)
    return {'content_correct': complete and value is not None and value == Fraction(expected),
            'trailing_json': complete and value is not None, 'complete': complete,
            'strict_correct': strict_grade(text, expected, finish_reason)['content_correct']}


def summarize(rows):
    return {'total': len(rows), **{key: sum(row['grade'][key] for row in rows)
            for key in ('content_correct', 'trailing_json', 'complete', 'strict_correct')}}


def test_cases():
    """Fresh deterministic test cases whose answers avoid every seed, 018 and 019 value."""
    used = {Fraction(row['target_response']['answer']) for items in generate().values() for row in items}
    forbidden, values, rng, rows = excluded_answers() | used, {}, random.Random(20020), []
    for subtype, templates in (('count_ratio', TEST_COUNT), ('residual_weight', TEST_RESIDUAL)):
        for index in range(24):
            n, d = pick(rng, 11, 39, False, forbidden, values, 1)
            template = templates[index % 4]
            text, total_given = template if subtype == 'count_ratio' else (template, False)
            row = record('test20', subtype, index, index % 4, text, TEST_NOUNS, n, d, rng, total_given)
            rows.append({'id': row['id'].replace('probability-019-', 'probability-020-'), 'subtype': subtype, 'wording': index % 4,
                         'prompt': row['prompt'], 'expected': row['target_response']['answer'], 'split': 'test'})
    if len({row['expected'] for row in rows}) != 48 or {Fraction(row['expected']) for row in rows} & forbidden:
        raise ValueError('Test answers repeat or overlap earlier values')
    return rows


def ratio_in_text(row):
    """Diagnostic only: whether the unreduced ratio appears in the kept response. Never used for filtering."""
    spec = row['specification']
    n = spec['numerator'] if row['subtype'] == 'count_ratio' else spec['total'] - sum(spec['known'])
    d = spec.get('denominator', spec.get('total'))
    return f'{n}/{d}' in row['response'] or f'\\frac{{{n}}}{{{d}}}' in row['response']


def select_targets(responses, minimum):
    kept = [row for row in responses if row['grade']['content_correct']]
    counts = {split: {name: sum(row['split'] == split and row['subtype'] == name for row in kept) for name in SUBTYPES}
              for split in ('train', 'validation')}
    enough = all(counts['train'][name] >= minimum['train_per_subtype'] and counts['validation'][name] >= minimum['validation_per_subtype']
                 for name in SUBTYPES)
    return kept, counts, enough


def audit_sample(kept):
    rng, sample = random.Random(20), []
    for split, size in (('train', 8), ('validation', 2)):
        for name in SUBTYPES:
            group = [row for row in kept if row['split'] == split and row['subtype'] == name]
            sample.extend(rng.sample(group, min(size, len(group))))
    return sample


def assess(base, candidate, gate, training_values, base_loss, candidate_loss):
    ids = [(row['id'], row['prompt_sha256']) for row in base]
    if len(ids) != 48 or len(set(ids)) != 48 or [(row['id'], row['prompt_sha256']) for row in candidate] != ids:
        raise ValueError('Expected 48 identical paired test cases')
    summaries = {'base': summarize(base), 'candidate': summarize(candidate)}
    subtypes = {phase: {name: summarize([row for row in rows if row['subtype'] == name]) for name in SUBTYPES}
                for phase, rows in (('base', base), ('candidate', candidate))}
    memorized = [row['id'] for row in candidate if row['grade']['complete'] and not row['grade']['content_correct']
                 and trailing_value(row['response']) in training_values]
    wins = [b['id'] for a, b in zip(base, candidate) if b['grade']['content_correct'] and not a['grade']['content_correct']]
    losses = [b['id'] for a, b in zip(base, candidate) if a['grade']['content_correct'] and not b['grade']['content_correct']]
    correct = {phase: value['content_correct'] for phase, value in summaries.items()}
    checks = {'accuracy': correct['candidate'] >= gate['minimum_candidate_correct'],
              'gain': correct['candidate'] - correct['base'] >= gate['minimum_gain_over_base'],
              'subtype_coverage': all(value['content_correct'] >= gate['minimum_per_subtype'] for value in subtypes['candidate'].values()),
              'no_subtype_regression': all(subtypes['candidate'][name]['content_correct'] >= subtypes['base'][name]['content_correct'] for name in SUBTYPES),
              'complete': summaries['candidate']['complete'] >= gate['minimum_complete'],
              'memorization': len(memorized) <= gate['maximum_memorized_wrong_answers'],
              'validation_loss_decreased': math.isfinite(base_loss) and math.isfinite(candidate_loss) and candidate_loss < base_loss}
    tokens = {phase: {'median': statistics.median(len(row['tokens']) for row in rows), 'maximum': max(len(row['tokens']) for row in rows)}
              for phase, rows in (('base', base), ('candidate', candidate))}
    distractor = {phase: {name: summarize([row for row in rows if row['subtype'] == name and row['wording'] == 3]) for name in SUBTYPES}
                  for phase, rows in (('base', base), ('candidate', candidate))}
    return {'passed': all(checks.values()), 'checks': checks, 'summaries': summaries, 'subtypes': subtypes,
            'memorized_wrong_answers': memorized, 'paired': {'wins': wins, 'losses': losses, 'mcnemar_p': mcnemar(len(wins), len(losses))},
            'output_tokens': tokens, 'distractor_wording': distractor,
            'validation_loss_before': base_loss, 'validation_loss_after': candidate_loss}


def read_ledger():
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else {'schema_version': 1, 'reviews': []}


def approved(run_dir):
    """True only if the latest review for this run is a human acceptance of the exact selected targets."""
    targets = run_dir / 'targets.json'
    reviews = [row for row in read_ledger()['reviews'] if row.get('run_id') == run_dir.name]
    latest = reviews[-1] if reviews else {}
    return bool(targets.exists() and latest.get('decision') == 'accept' and latest.get('reviewer', '').strip()
                and latest.get('note', '').strip() and latest.get('targets_sha256') == sha256(targets)
                and latest.get('audited_ids') == [row['id'] for row in audit_sample(json.loads(targets.read_text()))])


def record_review(run_dir, reviewer, decision, note):
    if decision not in ('accept', 'reject') or not reviewer.strip() or not note.strip():
        raise ValueError('Review requires accept/reject, a reviewer and a note')
    metadata = json.loads((run_dir / 'metadata.json').read_text())
    if metadata['status'] != 'awaiting_review':
        raise ValueError('Only a completed harvest awaiting review can be reviewed')
    ledger = read_ledger()
    ledger['reviews'].append({'run_id': run_dir.name, 'reviewer': reviewer, 'decision': decision, 'note': note,
                              'recorded_at': timestamp(), 'targets_sha256': sha256(run_dir / 'targets.json'),
                              'audited_ids': [row['id'] for row in audit_sample(json.loads((run_dir / 'targets.json').read_text()))]})
    save(LEDGER, ledger)


def verify_plan(run_dir, stage='harvest'):
    metadata = json.loads((run_dir / 'metadata.json').read_text())
    plan = metadata['plan']
    if plan_digest(plan) != metadata['plan_sha256']:
        raise ValueError('Frozen plan changed')
    for name, digest in plan['inputs'].items():
        if sha256(ROOT / name) != digest or sha256(run_dir / 'source' / name) != digest:
            raise ValueError(f'Frozen source/input changed: {name}')
    for name, digest in plan['generated'].items():
        if sha256(run_dir / name) != digest:
            raise ValueError(f'Prepared data changed: {name}')
    approved_bank()
    if stage == 'train':
        if not approved(run_dir):
            raise ValueError('Selected targets require a matching recorded human acceptance')
        for name, digest in metadata['stage_b']['generated'].items():
            if sha256(run_dir / name) != digest:
                raise ValueError(f'Training data changed: {name}')
    return metadata


def prepare():
    verify_dependencies()
    spec = json.loads(SPEC.read_text())
    if any(config().get(key) != value for key, value in spec['model'].items()):
        raise ValueError('Baseline differs from the declared tiny checkpoint')
    bank = approved_bank()
    prompts = [{'id': row['id'], 'subtype': row['subtype'], 'wording': row['wording'], 'split': row['split'],
                'prompt': row['prompt'], 'expected': row['target_response']['answer'], 'specification': row['specification']}
               for row in bank]
    test = test_cases()
    for row in test:
        for oracle in (json.dumps({'answer': row['expected']}), 'Work.\n```json\n' + json.dumps({'answer': row['expected']}) + '\n```'):
            if not grade(oracle, row['expected'])['content_correct']:
                raise ValueError('Oracle response failed trailing-JSON scoring')
    system = training_sample({**bank[0], 'category': 'probability'})['messages'][0]['content']
    settings = {**config(), **spec['resources'], **spec['decoding']}
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-experiment-020')
    run_dir.mkdir(parents=True)
    save(run_dir / 'prompts.json', prompts)
    save(run_dir / 'test.json', test)
    paths = list((ROOT / 'core1').glob('*.py')) + list((ROOT / 'tests').glob('*.py')) + [SPEC,
        ROOT / 'configs/baseline.json', ROOT / 'requirements.lock.txt', ROOT / 'pyproject.toml',
        ROOT / 'artifacts/model-manifest.json', BANK_PATH, BANK_REVIEW_PATH]
    inputs = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    for name in inputs:
        destination = run_dir / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    plan = {'specification': spec, 'config': settings, 'system_prompt': system, 'inputs': inputs,
            'generated': {name: sha256(run_dir / name) for name in ('prompts.json', 'test.json')},
            'training_answer_values': sorted({row['expected'] for row in prompts if row['split'] == 'train'}),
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
    from .training import supervised_loss
    import resource

    run_dir, phase = child.parent, child.name
    stage = 'train' if phase in ('train', 'candidate-512') else 'harvest'
    plan = verify_plan(run_dir, stage)['plan']
    verify_dependencies()
    settings, parameters = plan['config'], plan['specification']['training']
    mx.set_memory_limit(int(settings['mlx_memory_limit_gib'] * GIB))
    mx.set_cache_limit(32 * 1024 ** 2)
    mx.random.seed(parameters['seed'])
    adapter = run_dir / 'adapter'
    if phase == 'candidate-512':
        result = json.loads((run_dir / 'train/result.json').read_text())
        for name, digest in result['checkpoint_hashes'].items():
            if sha256(adapter / name) != digest:
                raise ValueError('Candidate checkpoint changed')
    model, tokenizer = load(verified_model(), trust_remote_code=False, adapter_path=str(adapter) if phase == 'candidate-512' else None)

    def mean_loss(samples):
        values = [float(supervised_loss(model, sample, projection='selected').item()) for sample in samples]
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Nonfinite loss')
        return sum(values) / len(values)

    info = {'phase': phase, **model_parameter_counts(model)}
    if phase == 'train':
        examples = json.loads((run_dir / 'examples.json').read_text())
        validation = json.loads((run_dir / 'validation-examples.json').read_text())
        model.freeze()
        linear_to_lora_layers(model, parameters['num_layers'], parameters['lora_parameters'])
        weights = dict(tree_flatten(model.trainable_parameters()))
        count = sum(array.size for array in weights.values())
        if (count != parameters['expected_trainable_parameters'] or count > parameters['maximum_trainable_parameters']
                or any(key.rsplit('.', 1)[-1] not in ('lora_a', 'lora_b') for key in weights)):
            raise ValueError(f'Adapter scope differs from declaration: {count} parameters')
        info.update(model_parameter_counts(model))
        loss_grad = nn.value_and_grad(model, lambda current, sample: supervised_loss(current, sample, projection='selected'))
        # Declared memory probe: one gradient on the longest example, discarded before training.
        mx.reset_peak_memory()
        value, grads = loss_grad(model, max(examples, key=lambda row: len(row['tokens'])))
        mx.eval(value, grads)
        info['probe_peak_mlx_gib'] = mx.get_peak_memory() / GIB
        del value, grads
        mx.clear_cache()
        if info['probe_peak_mlx_gib'] > settings['mlx_memory_limit_gib']:
            save(child / 'result.json', info)
            raise ValueError('Memory probe exceeded the declared MLX limit')
        rule = parameters['stopping_rule']
        model.eval()
        history = [mean_loss(validation)]
        model.train()
        optimizer = optim.Adam(learning_rate=parameters['learning_rate'])
        order, rng = [], random.Random(parameters['seed'])
        for _ in range(parameters['epochs']):
            epoch = list(range(len(examples)))
            rng.shuffle(epoch)
            order.extend(epoch)
        order = order[:parameters['maximum_updates']]
        completed, stopped = 0, False
        with (child / 'updates.jsonl').open('w') as output, (child / 'validation.jsonl').open('w') as checks:
            checks.write(json.dumps({'step': 0, 'validation_loss': history[0]}) + '\n')
            for step, index in enumerate(order, 1):
                value, grads = loss_grad(model, examples[index])
                grads, norm = optim.clip_grad_norm(grads, parameters['gradient_clip_norm'])
                mx.eval(value, norm)
                value, norm = float(value.item()), float(norm.item())
                if not math.isfinite(value) or not math.isfinite(norm):
                    raise ValueError('Nonfinite loss/gradient')
                optimizer.update(model, grads)
                mx.eval(model.trainable_parameters(), optimizer.state)
                output.write(json.dumps({'step': step, 'id': examples[index]['id'], 'loss': value, 'gradient_norm': norm}) + '\n')
                output.flush()
                del grads
                mx.clear_cache()
                completed = step
                if step % rule['check_every_updates'] == 0:
                    model.eval()
                    history.append(mean_loss(validation))
                    model.train()
                    checks.write(json.dumps({'step': step, 'validation_loss': history[-1]}) + '\n')
                    checks.flush()
                    print(f'Completed {step}/{len(order)} updates; validation loss {history[-1]:.4f}', flush=True)
                    if should_stop(history, rule):
                        stopped = True
                        break
        model.eval()
        final_loss = mean_loss(validation)
        adapter.mkdir()
        mx.save_safetensors(str(adapter / 'adapters.safetensors'), dict(tree_flatten(model.trainable_parameters())))
        if (adapter / 'adapters.safetensors').stat().st_size > parameters['maximum_adapter_bytes']:
            raise ValueError('Adapter storage budget exceeded')
        save(adapter / 'adapter_config.json', parameters)
        info.update({'completed_updates': completed, 'planned_updates': len(order), 'stopped_by_rule': stopped,
                     'validation_history': history, 'base_validation_loss': history[0], 'trainable_parameters': count,
                     'validation_loss': final_loss, 'checkpoint_hashes': {path.name: sha256(path) for path in adapter.iterdir()},
                     'checkpoint_bytes': {path.name: path.stat().st_size for path in adapter.iterdir()}})
    else:
        model.eval()
        if phase == 'candidate-512':
            saved = mx.load(str(adapter / 'adapters.safetensors'))
            loaded = dict(tree_flatten(model.parameters()))
            if not all(key in loaded and bool(mx.all(value == loaded[key]).item()) for key, value in saved.items()):
                raise ValueError('Adapter restoration mismatch')
            info['adapter_tensors_exact'] = True
            info['validation_loss'] = mean_loss(json.loads((run_dir / 'validation-examples.json').read_text()))
            if abs(info['validation_loss'] - result['validation_loss']) > 1e-5:
                raise ValueError('Restored validation loss differs')
            prompts = json.loads((run_dir / 'prompts.json').read_text())
            fit = [row for row in prompts if row['split'] == 'train'][::12]
            cases = json.loads((run_dir / 'test.json').read_text()) + [{**row, 'split': 'training_fit'} for row in fit]
        elif phase == 'baseline-512':
            cases = json.loads((run_dir / 'test.json').read_text())
        else:
            chunk = int(phase.rsplit('-', 1)[1]) - 1
            prompts = json.loads((run_dir / 'prompts.json').read_text())
            size = math.ceil(len(prompts) / HARVEST_CHUNKS)
            cases = prompts[chunk * size:(chunk + 1) * size]

        def generate_case(case):
            messages = [{'role': 'system', 'content': plan['system_prompt']}, {'role': 'user', 'content': case['prompt']}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            native = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)
            if tokens != native:
                raise ValueError('Prompt tokenization mismatch')
            mx.random.seed(parameters['seed'])
            pieces, generated, last = [], [], None
            started = time.perf_counter()
            for response in stream_generate(model, tokenizer, tokens, max_tokens=settings['max_tokens'],
                    sampler=make_sampler(temp=0), prefill_step_size=settings['prefill_step_size']):
                pieces.append(response.text)
                generated.append(response.token)
                last = response
            text = ''.join(pieces)
            return {**case, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(), 'rendered_prompt': prompt,
                    'prompt_tokens': tokens, 'response': text, 'tokens': generated, 'seconds': time.perf_counter() - started,
                    'finish_reason': last.finish_reason if last else 'empty',
                    'grade': grade(text, case['expected'], last.finish_reason if last else 'empty')}

        with (child / 'responses.jsonl').open('w') as output:
            for index, case in enumerate(cases):
                row = generate_case(case)
                if index == 0:
                    repeated = generate_case(case)
                    save(child / 'repeat.json', {'first': row, 'repeat': repeated})
                    if row['tokens'] != repeated['tokens']:
                        raise ValueError('Greedy repeat control failed')
                output.write(json.dumps(row) + '\n')
                output.flush()
                mx.clear_cache()
                print(f'{phase}: {index + 1}/{len(cases)} complete', flush=True)
    info.update({'peak_mlx_gib': mx.get_peak_memory() / GIB,
                 'peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GIB})
    save(child / 'result.json', info)


def launch(run_dir, metadata, phases, machine, plan):
    """Run guarded workers in order, recording results and resource peaks."""
    results = metadata.setdefault('phases', {})
    for phase in phases:
        verify_plan(run_dir, 'train' if phase in ('train', 'candidate-512') else 'harvest')
        child = run_dir / phase
        child.mkdir()
        save(child / 'metadata.json', {'status': 'running', 'plan_sha256': metadata['plan_sha256']})
        print(f'Starting {phase}: {run_dir}', flush=True)
        settings = dict(plan['config'])
        if phase == 'train':
            settings['run_timeout_seconds'] = settings['train_timeout_seconds']
        monitor([sys.executable, '-m', 'core1.experiment_020', '_worker', str(child)], child, settings, machine)
        results[phase] = json.loads((child / 'result.json').read_text())
        resources = json.loads((child / 'resources.json').read_text())
        results[phase]['peak_positive_system_swap_growth_mib'] = max(0, max(row['swap_used_mib'] for row in resources) - machine['swap_used_mib'])
        results[phase]['minimum_free_disk_gib'] = min(row['free_disk_gib'] for row in resources)
        save(run_dir / 'metadata.json', metadata)


def preflight(run_dir, metadata, plan):
    machine = doctor()
    declared = plan['specification']['preflight']
    samples = []
    for index in range(declared['swap_samples']):
        if index:
            time.sleep(declared['sample_interval_seconds'])
        samples.append({'recorded_at': timestamp(), 'swap_used_mib': swap_mib()})
    save(run_dir / f"preflight-{metadata['status']}.json", samples)
    if machine['free_disk_gib'] < plan['config']['minimum_free_disk_gib'] or max(row['swap_used_mib'] for row in samples) - samples[0]['swap_used_mib'] > declared['maximum_swap_increase_mib']:
        metadata.update({'status': 'blocked_preflight', 'finished_at': timestamp()})
        save(run_dir / 'metadata.json', metadata)
        raise RuntimeError('Preflight disk/swap check failed; no worker launched')
    return machine


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def harvest(run_dir):
    metadata = verify_plan(run_dir)
    if metadata['status'] != 'prepared':
        raise ValueError('Only an untouched plan may harvest; no automatic retries')
    verify_dependencies()
    plan, spec = metadata['plan'], metadata['plan']['specification']
    machine = preflight(run_dir, metadata, plan)
    metadata.update({'status': 'harvesting', 'hardware_before_harvest': machine, 'started_at': timestamp()})
    save(run_dir / 'metadata.json', metadata)
    try:
        launch(run_dir, metadata, [f'harvest-{index}' for index in range(1, HARVEST_CHUNKS + 1)] + ['baseline-512'], machine, plan)
        responses = [row for index in range(1, HARVEST_CHUNKS + 1) for row in read_rows(run_dir / f'harvest-{index}/responses.jsonl')]
        base = read_rows(run_dir / 'baseline-512/responses.jsonl')
        if len(responses) != 280 or len(base) != 48:
            raise ValueError('Incomplete harvest or baseline')
        kept, counts, enough = select_targets(responses, spec['data']['minimum_kept'])
        targets = [{key: row[key] for key in ('id', 'subtype', 'wording', 'split', 'prompt', 'expected', 'specification', 'response', 'tokens', 'finish_reason')}
                   for row in kept]
        save(run_dir / 'targets.json', targets)
        summary = {'base_test': summarize(base), 'base_test_subtypes': {name: summarize([row for row in base if row['subtype'] == name]) for name in SUBTYPES},
                   'harvest': {split: summarize([row for row in responses if row['split'] == split]) for split in ('train', 'validation')},
                   'kept': counts, 'ratio_in_text': {name: sum(ratio_in_text(row) for row in targets if row['subtype'] == name) for name in SUBTYPES},
                   'targets_sha256': sha256(run_dir / 'targets.json')}
        if summary['base_test']['content_correct'] > spec['headroom_stop']['maximum_base_correct']:
            metadata['status'] = 'stopped_insufficient_headroom'
        elif not enough:
            metadata['status'] = 'stopped_insufficient_targets'
        else:
            metadata['status'] = 'awaiting_review'
            lines = ['# Experiment 020 audit sample', '', f"Run `{run_dir.name}`, targets sha256 `{summary['targets_sha256']}`.", '',
                     f"Kept targets: {json.dumps(counts)}. Read these base responses for wrong intermediate reasoning, then record a decision with "
                     '`python -m core1.experiment_020 review`. This file is a reading aid only, not an approval.', '']
            for number, row in enumerate(audit_sample(targets), 1):
                lines += [f"## {number}. {row['id']} ({row['split']}, {row['subtype']}, expected {row['expected']})", '', row['prompt'], '', '```text', row['response'], '```', '']
            (run_dir / 'audit-sample.md').write_text('\n'.join(lines))
        save(run_dir / 'harvest-summary.json', summary)
    except BaseException as error:
        metadata.update({'status': 'incomplete', 'failure': str(error)})
        raise
    finally:
        metadata['harvest_finished_at'] = timestamp()
        save(run_dir / 'metadata.json', metadata)
    print(json.dumps({'status': metadata['status'], **summary}, indent=2))


def train(run_dir):
    metadata = verify_plan(run_dir)
    if metadata['status'] != 'awaiting_review' or not approved(run_dir):
        raise ValueError('Training requires a completed harvest and a matching recorded human acceptance')
    verify_dependencies()
    plan, spec = metadata['plan'], metadata['plan']['specification']
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(verified_model(), local_files_only=True, trust_remote_code=False)
    targets = json.loads((run_dir / 'targets.json').read_text())

    def render(row):
        messages = [{'role': 'system', 'content': plan['system_prompt']}, {'role': 'user', 'content': row['prompt']},
                    {'role': 'assistant', 'content': row['response']}]
        return render_example(tokenizer, messages, row['id'])

    examples = [render(row) for row in targets if row['split'] == 'train']
    validation = [render(row) for row in targets if row['split'] == 'validation']
    if any(len(row['tokens']) > spec['training']['max_seq_length'] for row in examples + validation):
        raise ValueError('Kept target exceeds declared sequence cap')
    save(run_dir / 'examples.json', examples)
    save(run_dir / 'validation-examples.json', validation)
    metadata['stage_b'] = {'generated': {name: sha256(run_dir / name) for name in ('targets.json', 'examples.json', 'validation-examples.json')},
                           'max_training_tokens': max(len(row['tokens']) for row in examples + validation)}
    machine = preflight(run_dir, metadata, plan)
    metadata.update({'status': 'training', 'hardware_before_training': machine})
    save(run_dir / 'metadata.json', metadata)
    try:
        launch(run_dir, metadata, ['train', 'candidate-512'], machine, plan)
        base = read_rows(run_dir / 'baseline-512/responses.jsonl')
        rows = read_rows(run_dir / 'candidate-512/responses.jsonl')
        candidate = [row for row in rows if row['split'] == 'test']
        fit = [row for row in rows if row['split'] == 'training_fit']
        phases = metadata['phases']
        assessment = assess(base, candidate, spec['gate'], {Fraction(value) for value in plan['training_answer_values']},
                            phases['train']['base_validation_loss'], phases['candidate-512']['validation_loss'])
        assessment['training_fit'] = summarize(fit)
        metadata['status'] = 'single_task_gate_passed' if assessment['passed'] else 'single_task_gate_failed'
        save(run_dir / 'summary.json', {'status': metadata['status'], 'assessment': assessment, 'phases': phases,
             'harvest': json.loads((run_dir / 'harvest-summary.json').read_text()), 'claim': spec['scope'], 'next_decision': spec['decision']})
    except BaseException as error:
        metadata.update({'status': 'incomplete', 'failure': str(error)})
        save(run_dir / 'summary.json', {'status': 'incomplete', 'failure': str(error), 'completed_phases': metadata.get('phases', {})})
        raise
    finally:
        metadata['finished_at'] = timestamp()
        save(run_dir / 'metadata.json', metadata)
    print(json.dumps(json.loads((run_dir / 'summary.json').read_text()), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'harvest', 'review', 'train', '_worker'))
    parser.add_argument('run_dir', nargs='?', type=Path)
    parser.add_argument('--reviewer')
    parser.add_argument('--decision', choices=('accept', 'reject'))
    parser.add_argument('--note')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.run_dir is None:
        parser.error('harvest, review, train and _worker require a prepared directory')
    elif args.command == 'harvest':
        harvest(args.run_dir.resolve())
    elif args.command == 'review':
        if not (args.reviewer and args.decision and args.note):
            parser.error('review requires --reviewer, --decision and --note')
        record_review(args.run_dir.resolve(), args.reviewer, args.decision, args.note)
    elif args.command == 'train':
        train(args.run_dir.resolve())
    else:
        worker(args.run_dir.resolve())
