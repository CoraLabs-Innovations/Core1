"""Frozen experiment 019: generated single-task bank with a larger-budget base control."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

from .probability_bank import BANK_PATH, REVIEW_PATH, approved_bank, generate
from .responses import strict_json
from .runtime import GIB, ROOT, config, doctor, save, sha256, swap_mib, timestamp, verified_model, verify_dependencies
from .seed_data import training_sample
from .single_task import RATIONAL, grade, model_parameter_counts, plan_digest, summarize
from .supervision import render_example
from .supervisor import monitor

SPEC = ROOT / 'configs/experiment-019.json'
PHASES = ('baseline-128', 'baseline-512', 'train', 'candidate-128', 'candidate-512')
SUBTYPES = ('count_ratio', 'residual_weight')


def answer_value(text):
    """The whole-answer value grade() would score, or None. Never reads explanations."""
    try:
        parsed = strict_json(text)
        if isinstance(parsed, dict) and isinstance(parsed.get('answer'), str):
            text = parsed['answer']
    except (ValueError, TypeError):
        pass
    text = text.strip()
    try:
        return Fraction(text) if RATIONAL.fullmatch(text) else None
    except (ValueError, ZeroDivisionError):
        return None


def mcnemar(wins, losses):
    """Exact two-sided McNemar p-value from discordant pair counts."""
    total = wins + losses
    if not total:
        return 1.0
    return min(1.0, 2 * sum(math.comb(total, k) for k in range(min(wins, losses) + 1)) / 2 ** total)


def assess(rows, gate, training_values, base_loss, candidate_loss):
    test = {phase: [row for row in items if row['split'] == 'test'] for phase, items in rows.items()}
    ids = [(row['id'], row['subtype'], row['prompt_sha256']) for row in test['baseline-512']]
    if len(ids) != 48 or len(set(ids)) != 48 or any([(row['id'], row['subtype'], row['prompt_sha256']) for row in items] != ids for items in test.values()):
        raise ValueError('Expected 48 identical paired test cases in every phase')
    summaries = {phase: summarize(items) for phase, items in test.items()}
    candidate, base = test['candidate-128'], test['baseline-512']
    subtypes = {name: summarize([row for row in candidate if row['subtype'] == name]) for name in SUBTYPES}
    distractor = {phase: {name: summarize([row for row in test[phase] if row['subtype'] == name and row['wording'] == 3])
                          for name in SUBTYPES} for phase in ('baseline-512', 'candidate-128')}
    memorized = [row['id'] for row in candidate if row['grade']['complete'] and not row['grade']['content_correct']
                 and answer_value(row['response']) in training_values]
    wins = [b['id'] for a, b in zip(base, candidate) if b['grade']['content_correct'] and not a['grade']['content_correct']]
    losses = [b['id'] for a, b in zip(base, candidate) if a['grade']['content_correct'] and not b['grade']['content_correct']]
    checks = {'accuracy': summaries['candidate-128']['content_correct'] >= gate['minimum_candidate_128_correct'],
              'gain_over_base_512': summaries['candidate-128']['content_correct'] - summaries['baseline-512']['content_correct'] >= gate['minimum_gain_over_base_512'],
              'subtype_coverage': all(value['content_correct'] >= gate['minimum_per_subtype_128'] for value in subtypes.values()),
              'format': summaries['candidate-128']['format_valid'] >= gate['minimum_format_valid_128'],
              'memorization': len(memorized) <= gate['maximum_memorized_wrong_answers'],
              'validation_loss_decreased': math.isfinite(base_loss) and math.isfinite(candidate_loss) and candidate_loss < base_loss}
    return {'passed': all(checks.values()), 'checks': checks, 'summaries': summaries, 'candidate_128_subtypes': subtypes,
            'distractor_wording': distractor, 'memorized_wrong_answers': memorized,
            'paired_vs_base_512': {'wins': wins, 'losses': losses, 'mcnemar_p': mcnemar(len(wins), len(losses))},
            'validation_loss_before': base_loss, 'validation_loss_after': candidate_loss}


def should_stop(history, rule):
    """Declared rule: stop after `patience_checks` checks without the minimum relative improvement on the best loss."""
    best, stale = history[0], 0
    for value in history[1:]:
        if value < best * (1 - rule['minimum_relative_improvement']):
            best, stale = value, 0
        else:
            stale += 1
    return stale >= rule['patience_checks']


def phase_settings(plan, phase):
    settings = dict(plan['config'])
    if phase == 'train':
        settings['run_timeout_seconds'] = settings['train_timeout_seconds']
    return settings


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
    approved_bank()
    return metadata


def prepare():
    verify_dependencies()
    spec = json.loads(SPEC.read_text())
    if any(config().get(key) != value for key, value in spec['model'].items()):
        raise ValueError('Baseline differs from the declared tiny checkpoint')
    bank = approved_bank()
    splits = generate()
    train = [row for row in bank if row['split'] == 'train']
    validation = [row for row in bank if row['split'] == 'validation']
    if len(train) != 240 or len(validation) != 40 or len(splits['test']) != 48:
        raise ValueError('Bank sizes differ from the declaration')
    from transformers import AutoTokenizer
    model_path = verified_model()
    if json.loads((model_path / 'config.json').read_text())['quantization']['bits'] != 4:
        raise ValueError('Expected unchanged packed 4-bit weights')
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    examples = [render_example(tokenizer, training_sample(row)['messages'], row['id']) for row in train]
    validation_examples = [render_example(tokenizer, training_sample(row)['messages'], row['id']) for row in validation]
    if any(len(row['tokens']) > spec['training']['max_seq_length'] for row in examples + validation_examples):
        raise ValueError('Generated example exceeds declared sequence cap')
    system = training_sample(train[0])['messages'][0]['content']

    def case(row):
        return {'id': row['id'], 'subtype': row['subtype'], 'wording': row['wording'], 'prompt': row['prompt'],
                'expected': row['target_response']['answer'], 'split': row['split']}

    test = [case(row) for row in splits['test']]
    # Every twelfth training record gives ten fit cases per subtype.
    fit = [case(row) for row in train[::12]]
    for row in test:
        if not grade(json.dumps({'explanation': 'Oracle.', 'answer': row['expected']}), row['expected'])['strict_correct']:
            raise ValueError('Oracle target failed scoring')
    settings = {**config(), **spec['resources'], **spec['decoding']}
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-experiment-019')
    run_dir.mkdir(parents=True)
    save(run_dir / 'examples.json', examples)
    save(run_dir / 'validation-examples.json', validation_examples)
    save(run_dir / 'test.json', test)
    save(run_dir / 'training-cases.json', fit)
    paths = list((ROOT / 'core1').glob('*.py')) + list((ROOT / 'tests').glob('*.py')) + [SPEC,
        ROOT / 'configs/baseline.json', ROOT / 'requirements.lock.txt', ROOT / 'pyproject.toml',
        ROOT / 'artifacts/model-manifest.json', BANK_PATH, REVIEW_PATH]
    inputs = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    for name in inputs:
        destination = run_dir / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    generated = ('examples.json', 'validation-examples.json', 'test.json', 'training-cases.json')
    plan = {'specification': spec, 'config': settings, 'system_prompt': system, 'inputs': inputs,
            'generated': {name: sha256(run_dir / name) for name in generated},
            'training_answer_values': sorted({row['target_response']['answer'] for row in train}),
            'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
            'max_training_tokens': max(len(row['tokens']) for row in examples + validation_examples)}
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
    kind, budget = (phase.split('-') + [None])[:2]
    plan = verify_plan(run_dir)['plan']
    verify_dependencies()
    settings, parameters = plan['config'], plan['specification']['training']
    mx.set_memory_limit(int(settings['mlx_memory_limit_gib'] * GIB))
    mx.set_cache_limit(32 * 1024 ** 2)
    mx.random.seed(parameters['seed'])
    adapter = run_dir / 'adapter'
    if kind == 'candidate':
        result = json.loads((run_dir / 'train/result.json').read_text())
        for name, digest in result['checkpoint_hashes'].items():
            if sha256(adapter / name) != digest:
                raise ValueError('Candidate checkpoint changed')
    model, tokenizer = load(verified_model(), trust_remote_code=False, adapter_path=str(adapter) if kind == 'candidate' else None)
    examples = json.loads((run_dir / 'examples.json').read_text())
    validation = json.loads((run_dir / 'validation-examples.json').read_text())

    def mean_loss(samples):
        values = [float(supervised_loss(model, sample, projection='selected').item()) for sample in samples]
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Nonfinite loss')
        return sum(values) / len(values)

    info = {'phase': phase, **model_parameter_counts(model)}
    if kind == 'train':
        model.freeze()
        linear_to_lora_layers(model, parameters['num_layers'], parameters['lora_parameters'])
        weights = dict(tree_flatten(model.trainable_parameters()))
        count = sum(array.size for array in weights.values())
        if (count != parameters['expected_trainable_parameters'] or count > parameters['maximum_trainable_parameters']
                or any(key.rsplit('.', 1)[-1] not in ('lora_a', 'lora_b') for key in weights)):
            raise ValueError(f'Adapter scope differs from declaration: {count} parameters')
        info.update(model_parameter_counts(model))
        rule = parameters['stopping_rule']
        model.eval()
        history = [mean_loss(validation)]
        model.train()
        optimizer = optim.Adam(learning_rate=parameters['learning_rate'])
        loss_grad = nn.value_and_grad(model, lambda current, sample: supervised_loss(current, sample, projection='selected'))
        order, rng = [], random.Random(parameters['seed'])
        for _ in range(parameters['epochs']):
            epoch = list(range(len(examples)))
            rng.shuffle(epoch)
            order.extend(epoch)
        if len(order) != parameters['maximum_updates']:
            raise ValueError('Update allocation differs from declaration')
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
        info.update({'completed_updates': completed, 'stopped_by_rule': stopped, 'validation_history': history,
                     'trainable_parameters': count, 'validation_loss': final_loss,
                     'checkpoint_hashes': {path.name: sha256(path) for path in adapter.iterdir()},
                     'checkpoint_bytes': {path.name: path.stat().st_size for path in adapter.iterdir()}})
    else:
        model.eval()
        budget = int(budget)
        if kind == 'candidate':
            saved = mx.load(str(adapter / 'adapters.safetensors'))
            loaded = dict(tree_flatten(model.parameters()))
            if not all(key in loaded and bool(mx.all(value == loaded[key]).item()) for key, value in saved.items()):
                raise ValueError('Adapter restoration mismatch')
            info['adapter_tensors_exact'] = True
        cases = json.loads((run_dir / 'test.json').read_text())
        if budget == 128:
            info['validation_loss'] = mean_loss(validation)
            if kind == 'candidate' and abs(info['validation_loss'] - result['validation_loss']) > 1e-5:
                raise ValueError('Restored validation loss differs')
            cases += json.loads((run_dir / 'training-cases.json').read_text())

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
            for response in stream_generate(model, tokenizer, tokens, max_tokens=budget,
                    sampler=make_sampler(temp=0), prefill_step_size=settings['prefill_step_size']):
                pieces.append(response.text)
                generated.append(response.token)
                last = response
            text = ''.join(pieces)
            return {**case, 'budget': budget, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(), 'rendered_prompt': prompt,
                    'prompt_tokens': tokens, 'response': text, 'tokens': generated, 'seconds': time.perf_counter() - started,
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
    spec = plan['specification']
    machine = doctor()
    preflight = spec['preflight']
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
    phases, rows = {}, {}
    try:
        for phase in PHASES:
            verify_plan(run_dir)
            child = run_dir / phase
            child.mkdir()
            save(child / 'metadata.json', {'status': 'running', 'plan_sha256': metadata['plan_sha256']})
            print(f'Starting {phase}: {run_dir}', flush=True)
            monitor([sys.executable, '-m', 'core1.experiment_019', '_worker', str(child)], child, phase_settings(plan, phase), machine)
            phases[phase] = json.loads((child / 'result.json').read_text())
            resources = json.loads((child / 'resources.json').read_text())
            phases[phase]['peak_positive_system_swap_growth_mib'] = max(0, max(row['swap_used_mib'] for row in resources) - machine['swap_used_mib'])
            phases[phase]['minimum_free_disk_gib'] = min(row['free_disk_gib'] for row in resources)
            if phase != 'train':
                rows[phase] = [json.loads(line) for line in (child / 'responses.jsonl').read_text().splitlines()]
            if phase == 'baseline-512':
                base = summarize([row for row in rows[phase] if row['split'] == 'test'])
                if base['total'] != 48:
                    raise ValueError('Incomplete baseline')
                if base['content_correct'] > spec['headroom_stop']['maximum_base_512_correct']:
                    metadata['status'] = 'stopped_insufficient_headroom'
                    save(run_dir / 'summary.json', {'status': metadata['status'], 'baseline_512': base,
                        'baseline_128': summarize([row for row in rows['baseline-128'] if row['split'] == 'test']), 'phases': phases})
                    break
        else:
            values = {Fraction(value) for value in plan['training_answer_values']}
            assessment = assess(rows, spec['gate'], values, phases['baseline-128']['validation_loss'], phases['candidate-128']['validation_loss'])
            metadata['status'] = 'single_task_gate_passed' if assessment['passed'] else 'single_task_gate_failed'
            save(run_dir / 'summary.json', {'status': metadata['status'], 'assessment': assessment, 'phases': phases,
                'claim': spec['scope'], 'next_decision': spec['decision']})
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
