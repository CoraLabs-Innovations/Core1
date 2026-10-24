"""Frozen single-task learning pilot using unchanged human-approved examples."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

from .responses import strict_json
from .runtime import GIB, ROOT, config, doctor, save, sha256, swap_mib, timestamp, verified_model, verify_dependencies
from .seed_data import DATA_PATH, REVIEW_PATH, approved_rows, content_hash, load_candidates, training_sample, validate_candidates
from .supervision import render_example
from .supervisor import monitor

SPEC = ROOT / 'configs/experiment-018.json'
RATIONAL = re.compile(r'[+-]?\d+(?:/\d+|\.\d+)?')


def approved_training():
    candidates = load_candidates()
    validate_candidates(candidates)
    selected = [row for row in approved_rows(candidates, json.loads(REVIEW_PATH.read_text())) if row['category'] == 'probability']
    expected = [row for row in candidates if row['category'] == 'probability']
    if len(selected) != 10 or {row['id'] for row in selected} != {row['id'] for row in expected}:
        raise ValueError('All ten unchanged probability seeds require recorded human acceptance')
    return selected


def evaluation_cases(training):
    excluded = {Fraction(row['target_response']['answer']) for row in training}
    ratios = [(n, d) for d in range(11, 40) for n in range(2, d - 1)
              if Fraction(n, d) not in excluded and math.gcd(n, d) == 1]
    random.Random(18018).shuffle(ratios)
    count_templates = [
        'A container holds {n} marked pieces and {other} unmarked pieces. Every piece is equally likely to be selected. What is the probability of selecting a marked piece?',
        'Of {d} equally likely numbered entries, exactly {n} satisfy a condition. Select one entry uniformly. What is the probability that the condition holds?',
        'A uniformly shuffled set contains {n} violet cards and {other} white cards. What is the probability that the first card is violet?',
        'Choose one item uniformly from a stock of {d} items. Exactly {n} are certified. What is the probability that the chosen item is certified?'
    ]
    residual_templates = [
        'Exactly three mutually exclusive outcomes have integer weights summing to {d}. The first two weights are {a} and {b}. Probabilities are proportional to the weights. What is the probability of the third outcome?',
        'A weighted selector has only outcomes L, M and N. Total weight is {d}; L weighs {a} and M weighs {b}. What is P(N) if selection probability is proportional to weight?',
        'The weights of three exhaustive, mutually exclusive categories total {d}. Categories X and Y have weights {a} and {b}. What is the probability of category Z under proportional sampling?',
        'Three outcomes exhaust a random experiment. Their probabilities equal their integer weights divided by {d}. Two weights are {a} and {b}. What is the probability of the remaining outcome?'
    ]
    rows = []
    for index, (n, d) in enumerate(ratios[:40]):
        subtype = 'count_ratio' if index < 20 else 'residual_weight'
        a, b = (d - n) // 2, d - n - (d - n) // 2
        templates = count_templates if index < 20 else residual_templates
        prompt = templates[index % 4].format(n=n, d=d, other=d-n, a=a, b=b) + ' Answer an exact fraction.'
        # Independently count favorable unit-weight outcomes to check the fraction.
        favorable = sum(position < (n if index < 20 else d - a - b) for position in range(d))
        target = str(Fraction(favorable, d))
        rows.append({'id': f'probability-018-{index + 1:02}', 'subtype': subtype, 'prompt': prompt,
                     'expected': target, 'split': 'development_018', 'numerator': n, 'denominator': d,
                     'known_weights': [a, b] if index >= 20 else None, 'wording': index % 4})
    if len({row['expected'] for row in rows}) != 40 or any(Fraction(row['expected']) in excluded for row in rows):
        raise ValueError('Evaluation answers duplicate training or each other')
    if {row['prompt'] for row in rows} & {row['prompt'] for row in training}:
        raise ValueError('Training/evaluation prompt overlap')
    return rows


def grade(text, expected, finish_reason='stop'):
    value, format_valid = None, False
    try:
        parsed = strict_json(text)
        if isinstance(parsed, dict) and isinstance(parsed.get('answer'), str):
            value = parsed['answer'].strip()
            format_valid = (set(parsed) == {'answer', 'explanation'} and
                            isinstance(parsed['explanation'], str) and bool(parsed['explanation'].strip()))
    except (ValueError, TypeError):
        pass
    if value is None and RATIONAL.fullmatch(text.strip()):
        value = text.strip()
    valid_number = bool(value is not None and RATIONAL.fullmatch(value))
    correct = False
    if valid_number:
        try:
            correct = Fraction(value) == Fraction(expected)
        except (ValueError, ZeroDivisionError):
            pass
    complete = finish_reason == 'stop'
    return {'content_correct': correct and complete, 'format_valid': format_valid and complete,
            'fraction_syntax': valid_number and '.' not in value and complete,
            'strict_correct': correct and format_valid and complete, 'complete': complete}


def summarize(rows):
    return {'total': len(rows), **{key: sum(row['grade'][key] for row in rows)
            for key in ('content_correct', 'format_valid', 'fraction_syntax', 'strict_correct', 'complete')}}


def assess(before, after, gate, before_loss, after_loss):
    if len(before) != 40 or len(after) != 40 or len({row['id'] for row in before}) != 40:
        raise ValueError('Expected forty unique paired development cases')
    if [(row['id'], row['subtype'], row['prompt_sha256']) for row in before] != [(row['id'], row['subtype'], row['prompt_sha256']) for row in after]:
        raise ValueError('Mismatched paired cases or prompts')
    base, candidate = summarize(before), summarize(after)
    subtypes = {name: summarize([row for row in after if row['subtype'] == name]) for name in ('count_ratio', 'residual_weight')}
    wins = [b['id'] for a, b in zip(before, after) if b['grade']['content_correct'] and not a['grade']['content_correct']]
    losses = [b['id'] for a, b in zip(before, after) if a['grade']['content_correct'] and not b['grade']['content_correct']]
    checks = {'accuracy': candidate['content_correct'] >= gate['minimum_correct'],
              'gain': candidate['content_correct'] - base['content_correct'] >= gate['minimum_gain'],
              'subtype_coverage': all(value['content_correct'] >= gate['minimum_per_subtype'] for value in subtypes.values()),
              'format': candidate['format_valid'] >= gate['minimum_format_valid'],
              'complete': base['complete'] == candidate['complete'] == 40,
              'training_loss_decreased': math.isfinite(after_loss) and math.isfinite(before_loss) and after_loss < before_loss}
    return {'passed': all(checks.values()), 'checks': checks, 'base': base, 'candidate': candidate,
            'candidate_subtypes': subtypes, 'paired_wins': wins, 'paired_losses': losses,
            'training_loss_before': before_loss, 'training_loss_after': after_loss}


def plan_digest(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def model_parameter_counts(model):
    from mlx.utils import tree_flatten
    from mlx_lm.utils import get_total_parameters
    # The pinned helper counts leaf modules, omitting LoRA tensors on parents.
    base = get_total_parameters(model)
    adapter = sum(value.size for key, value in tree_flatten(model.parameters())
                  if key.rsplit('.', 1)[-1] in ('lora_a', 'lora_b'))
    return {'base_model_parameters': base, 'adapter_parameters': adapter,
            'total_model_parameters': base + adapter}


def verify_plan(run_dir):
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
    if {row['id']: content_hash(row) for row in approved_training()} != plan['approved_hashes']:
        raise ValueError('Training approval changed')
    return metadata


def prepare():
    verify_dependencies()
    spec = json.loads(SPEC.read_text())
    if any(config().get(key) != value for key, value in spec['model'].items()):
        raise ValueError('Baseline differs from the declared tiny checkpoint')
    training = approved_training()
    from transformers import AutoTokenizer
    model_path = verified_model()
    if json.loads((model_path / 'config.json').read_text())['quantization']['bits'] != 4:
        raise ValueError('Expected unchanged packed 4-bit weights')
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    examples = [render_example(tokenizer, training_sample(row)['messages'], row['id']) for row in training]
    if any(len(row['tokens']) > spec['training']['max_seq_length'] for row in examples):
        raise ValueError('Complete approved example exceeds declared sequence cap')
    system = training_sample(training[0])['messages'][0]['content']
    if any(training_sample(row)['messages'][0]['content'] != system for row in training):
        raise ValueError('Training protocols differ')
    evaluation = evaluation_cases(training)
    for row in evaluation:
        if not grade(json.dumps({'answer': row['expected'], 'explanation': 'Oracle.'}), row['expected'])['strict_correct']:
            raise ValueError('Oracle target failed scoring')
    settings = {**config(), **spec['resources'], **spec['decoding']}
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-single-task-018')
    run_dir.mkdir(parents=True)
    save(run_dir / 'examples.json', examples)
    save(run_dir / 'development.json', evaluation)
    train_cases = [{'id': row['id'], 'prompt': row['prompt'], 'expected': row['target_response']['answer'],
                    'subtype': row['specification']['kind'], 'split': 'training'} for row in training]
    save(run_dir / 'training-cases.json', train_cases)
    paths = list((ROOT / 'core1').glob('*.py')) + list((ROOT / 'tests').glob('*.py')) + [SPEC,
        ROOT / 'configs/baseline.json', ROOT / 'configs/family-splits.json', ROOT / 'requirements.lock.txt',
        ROOT / 'pyproject.toml', ROOT / 'artifacts/model-manifest.json', DATA_PATH, REVIEW_PATH]
    inputs = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    for name in inputs:
        destination = run_dir / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    plan = {'specification': spec, 'config': settings, 'system_prompt': system,
            'inputs': inputs, 'approved_hashes': {row['id']: content_hash(row) for row in training},
            'generated': {name: sha256(run_dir / name) for name in ('examples.json', 'development.json', 'training-cases.json')},
            'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
            'max_training_tokens': max(len(row['tokens']) for row in examples)}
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
    plan = verify_plan(run_dir)['plan']
    verify_dependencies()
    settings, parameters = plan['config'], plan['specification']['training']
    mx.set_memory_limit(int(settings['mlx_memory_limit_gib'] * GIB))
    mx.set_cache_limit(32 * 1024 ** 2)
    mx.random.seed(parameters['seed'])
    adapter = run_dir / 'adapter'
    if phase == 'candidate':
        result = json.loads((run_dir / 'train/result.json').read_text())
        for name, digest in result['checkpoint_hashes'].items():
            if sha256(adapter / name) != digest:
                raise ValueError('Candidate checkpoint changed')
    model, tokenizer = load(verified_model(), trust_remote_code=False, adapter_path=str(adapter) if phase == 'candidate' else None)
    examples = json.loads((run_dir / 'examples.json').read_text())

    def loss(sample):
        return supervised_loss(model, sample, projection='selected')

    def mean_loss():
        values = [float(loss(sample).item()) for sample in examples]
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Nonfinite training loss')
        return sum(values) / len(values)

    info = {'phase': phase, **model_parameter_counts(model)}
    if phase == 'train':
        model.freeze()
        linear_to_lora_layers(model, parameters['num_layers'], parameters['lora_parameters'])
        weights = dict(tree_flatten(model.trainable_parameters()))
        count = sum(array.size for array in weights.values())
        if not weights or count > parameters['maximum_trainable_parameters'] or any(key.rsplit('.', 1)[-1] not in ('lora_a', 'lora_b') for key in weights):
            raise ValueError('Adapter exceeds declared scope')
        info.update(model_parameter_counts(model))
        model.train()
        optimizer = optim.Adam(learning_rate=parameters['learning_rate'])
        loss_grad = nn.value_and_grad(model, lambda current, sample: supervised_loss(current, sample, projection='selected'))
        order, rng = [], random.Random(parameters['seed'])
        for _ in range(parameters['epochs']):
            epoch = list(range(len(examples)))
            rng.shuffle(epoch)
            order.extend(epoch)
        if len(order) != parameters['updates']:
            raise ValueError('Update allocation differs from declaration')
        with (child / 'updates.jsonl').open('w') as output:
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
                if step % 10 == 0:
                    print(f'Completed {step}/{len(order)} updates', flush=True)
        model.eval()
        final_loss = mean_loss()
        adapter.mkdir()
        mx.save_safetensors(str(adapter / 'adapters.safetensors'), dict(tree_flatten(model.trainable_parameters())))
        if (adapter / 'adapters.safetensors').stat().st_size > parameters['maximum_adapter_bytes']:
            raise ValueError('Adapter storage budget exceeded')
        save(adapter / 'adapter_config.json', parameters)
        # Optimizer arrays are archived for inspection; this experiment does not resume.
        state = dict(tree_flatten(optimizer.state))
        mx.save_safetensors(str(adapter / 'optimizer.safetensors'), {key: value for key, value in state.items() if isinstance(value, mx.array)})
        save(adapter / 'optimizer-scalars.json', {key: value for key, value in state.items() if not isinstance(value, mx.array)})
        info.update({'completed_updates': len(order), 'trainable_parameters': count, 'training_loss': final_loss,
                     'checkpoint_hashes': {path.name: sha256(path) for path in adapter.iterdir()},
                     'checkpoint_bytes': {path.name: path.stat().st_size for path in adapter.iterdir()}})
    else:
        model.eval()
        if phase == 'candidate':
            saved = mx.load(str(adapter / 'adapters.safetensors'))
            loaded = dict(tree_flatten(model.parameters()))
            if not all(key in loaded and bool(mx.all(value == loaded[key]).item()) for key, value in saved.items()):
                raise ValueError('Adapter restoration mismatch')
            info['adapter_tensors_exact'] = True
        info['training_loss'] = mean_loss()
        if phase == 'candidate' and abs(info['training_loss'] - result['training_loss']) > 1e-5:
            raise ValueError('Restored training loss differs')
        cases = json.loads((run_dir / 'development.json').read_text()) + json.loads((run_dir / 'training-cases.json').read_text())

        def generate(case):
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
                    'prompt_tokens': tokens, 'response': text,
                    'tokens': generated, 'seconds': time.perf_counter() - started,
                    'grade': grade(text, case['expected'], last.finish_reason if last else 'empty')}

        with (child / 'responses.jsonl').open('w') as output:
            for index, case in enumerate(cases):
                row = generate(case)
                if index == 0:
                    repeated = generate(case)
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


def run(run_dir):
    metadata = verify_plan(run_dir)
    if metadata['status'] != 'prepared':
        raise ValueError('Only an untouched plan may run; no automatic retries')
    verify_dependencies()
    plan = metadata['plan']
    machine = doctor()
    preflight = plan['specification']['preflight']
    samples = []
    for index in range(preflight['swap_samples']):
        if index:
            time.sleep(preflight['sample_interval_seconds'])
        samples.append({'recorded_at': timestamp(), 'swap_used_mib': swap_mib()})
    save(run_dir / 'preflight.json', samples)
    if machine['free_disk_gib'] < plan['config']['minimum_free_disk_gib'] or max(row['swap_used_mib'] for row in samples) - samples[0]['swap_used_mib'] > preflight['maximum_swap_increase_mib']:
        metadata.update({'status': 'blocked_preflight', 'hardware_before': machine, 'finished_at': timestamp()})
        save(run_dir / 'metadata.json', metadata)
        raise RuntimeError('Preflight disk/swap check failed; no worker launched')
    metadata.update({'status': 'running', 'hardware_before': machine, 'started_at': timestamp()})
    save(run_dir / 'metadata.json', metadata)
    phases = {}
    try:
        for phase in ('baseline', 'train', 'candidate'):
            verify_plan(run_dir)
            child = run_dir / phase
            child.mkdir()
            save(child / 'metadata.json', {'status': 'running', 'plan_sha256': metadata['plan_sha256']})
            print(f'Starting {phase}: {run_dir}', flush=True)
            monitor([sys.executable, '-m', 'core1.single_task', '_worker', str(child)], child, plan['config'], machine)
            phases[phase] = json.loads((child / 'result.json').read_text())
            resources = json.loads((child / 'resources.json').read_text())
            phases[phase]['peak_positive_system_swap_growth_mib'] = max(0, max(row['swap_used_mib'] for row in resources) - machine['swap_used_mib'])
            phases[phase]['minimum_free_disk_gib'] = min(row['free_disk_gib'] for row in resources)
            if phase == 'baseline':
                rows = [json.loads(line) for line in (child / 'responses.jsonl').read_text().splitlines()]
                before = [row for row in rows if row['split'] == 'development_018']
                if len(before) != 40:
                    raise ValueError('Incomplete baseline')
                if summarize(before)['content_correct'] > 40 - plan['specification']['gate']['minimum_gain']:
                    metadata['status'] = 'stopped_insufficient_headroom'
                    save(run_dir / 'summary.json', {'status': metadata['status'], 'baseline': summarize(before), 'phases': phases})
                    break
        else:
            rows = [json.loads(line) for line in (run_dir / 'candidate/responses.jsonl').read_text().splitlines()]
            after = [row for row in rows if row['split'] == 'development_018']
            assessment = assess(before, after, plan['specification']['gate'], phases['baseline']['training_loss'], phases['candidate']['training_loss'])
            metadata['status'] = 'single_task_gate_passed' if assessment['passed'] else 'single_task_gate_failed'
            save(run_dir / 'summary.json', {'status': metadata['status'], 'assessment': assessment, 'phases': phases,
                'claim': plan['specification']['scope'], 'next_decision': plan['specification']['decision']})
    except BaseException as error:
        metadata.update({'status': 'incomplete', 'failure': str(error)})
        save(run_dir / 'summary.json', {'status': 'incomplete', 'failure': str(error), 'completed_phases': phases})
        raise
    finally:
        metadata['finished_at'] = timestamp()
        save(run_dir / 'metadata.json', metadata)
    print(json.dumps(json.loads((run_dir / 'summary.json').read_text()), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', '_worker'))
    parser.add_argument('run_dir', nargs='?', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.run_dir is None:
        parser.error('run and _worker require a prepared directory')
    elif args.command == 'run':
        run(args.run_dir.resolve())
    else:
        worker(args.run_dir.resolve())
