"""Prompt integrity and explicitly selected CPU/Metal inference diagnostics."""

import argparse
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

from .checkpoint_diagnostic import compare_rows
from .evaluation_data import BANK, load_bank
from .inference_diagnostic import verify_inputs
from .precision_diagnostic import artifact_reference, verify_artifact
from .protocol_diagnostic import BARE
from .readiness import retention_readiness
from .responses import grade_generation
from .runtime import GIB, ROOT, config, doctor, environment, save, sha256, timestamp, verified_model, verify_dependencies
from .supervisor import monitor

SPEC = ROOT / 'configs/experiment-015.json'


def generated_text_tokens(tokens, finish, eos):
    if finish == 'stop':
        if not tokens or tokens[-1] not in eos:
            raise ValueError('Stopped generation lacks terminal EOS')
        return tokens[:-1]
    if finish != 'length' or any(token in eos for token in tokens):
        raise ValueError('Invalid generation termination')
    return tokens


def audit_row(row, case, tokenizer, raw):
    prompt = tokenizer.apply_chat_template([{'role': 'system', 'content': BARE},
        {'role': 'user', 'content': case['prompt']}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    direct = tokenizer.apply_chat_template([{'role': 'system', 'content': BARE},
        {'role': 'user', 'content': case['prompt']}], tokenize=True, add_generation_prompt=True, enable_thinking=False)
    encoded = tokenizer.encode(prompt, add_special_tokens=tokenizer.bos_token is None or not prompt.startswith(tokenizer.bos_token))
    output_ids = generated_text_tokens(row['generated_tokens'], row['finish_reason'], tokenizer.eos_token_ids)
    checks = {'raw_prompt_equal': prompt == row['raw_prompt'], 'template_ids_equal': direct == row['prompt_tokens'],
        'wrapper_ids_equal': encoded == row['prompt_tokens'],
        'raw_ids_equal': raw.encode(prompt, add_special_tokens=False).ids == row['prompt_tokens'],
        'prompt_roundtrip_equal': raw.decode(row['prompt_tokens'], skip_special_tokens=False) == prompt,
        'response_decode_equal': raw.decode(output_ids, skip_special_tokens=False) == row['response'],
        'grade_equal': grade_generation(row['response'], case, row['finish_reason'], 'answer_only') == row['grade']}
    return {'id': case['id'], 'passed': all(checks.values()), 'checks': checks}


def audit(spec, paths, cases):
    from mlx_lm.utils import load_config, load_tokenizer
    from tokenizers import Tokenizer
    reference = ROOT / spec['reference_run']
    report = json.loads((ROOT / spec['reference_report']).read_text())
    rows = []
    for name, arm in report['arms'].items():
        path = reference / name / 'responses.jsonl'
        if sha256(path) != arm['responses_sha256']:
            raise ValueError(f'Reference responses changed: {name}')
        model_path = paths['qwen3_5_2b' if name == 'original_greedy' else 'qwen3_1_7b']
        tokenizer = load_tokenizer(model_path, {'trust_remote_code': False},
            eos_token_ids=load_config(model_path).get('eos_token_id'))
        raw = Tokenizer.from_file(str(model_path / 'tokenizer.json'))
        responses = [json.loads(line) for line in path.read_text().splitlines()]
        if [row['id'] for row in responses] != [case['id'] for case in cases]:
            raise ValueError('Reference case order changed')
        rows.extend({'arm': name, **audit_row(row, case, tokenizer, raw)} for row, case in zip(responses, cases))
    return {'passed': all(row['passed'] for row in rows), 'total': len(rows), 'rows': rows}


def numerical_difference(left, right):
    import numpy as np
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if left.ndim != 1 or left.shape != right.shape or left.size < 10:
        raise ValueError('Incompatible log-probability vectors')
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return {'finite': False, 'flagged': True}
    diff = left - right
    maximum = float(np.max(np.abs(diff)))
    same = int(np.argmax(left)) == int(np.argmax(right))
    return {'finite': True, 'max_absolute_difference': maximum,
        'rms_difference': float(math.sqrt(float(np.mean(diff * diff)))), 'argmax_equal': same,
        'top_ten_overlap': len(set(np.argsort(left)[-10:]) & set(np.argsort(right)[-10:])),
        'flagged': maximum > 0.5 or not same}


def worker(run_dir):
    metadata = json.loads((run_dir / 'metadata.json').read_text())
    verify_inputs(metadata)
    verify_dependencies()
    import mlx.core as mx
    arm, settings = metadata['arm'], metadata['config']
    device = mx.cpu if arm['device'] == 'cpu' else mx.gpu
    mx.set_default_device(device)
    stream = mx.new_stream(device)
    mx.set_memory_limit(int(settings['mlx_memory_limit_gib'] * GIB))
    mx.set_cache_limit(128 * 1024 ** 2)
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    path = verify_artifact(metadata['candidate_artifact']) if arm['model'] == 'qwen3_1_7b' else verified_model()
    model, tokenizer = load(path, trust_remote_code=False)
    save(run_dir / 'device.json', {'default_device': str(mx.default_device()), 'generation_stream': str(stream)})
    reference = ROOT / metadata['specification']['reference_run'] / arm['reference_arm'] / 'responses.jsonl'
    prompts = [json.loads(line) for line in reference.read_text().splitlines()]
    with (run_dir / 'responses.jsonl').open('w') as output:
        for case, source in zip(metadata['cases'], prompts):
            mx.random.seed(17)
            tokens = source['prompt_tokens']
            started, first = time.perf_counter(), None
            parts, generated = [], []
            for response in stream_generate(model, tokenizer, tokens, stream=stream, sampler=make_sampler(temp=0.0),
                    max_tokens=settings['max_tokens'], prefill_step_size=settings['prefill_step_size']):
                if first is None:
                    first = time.perf_counter() - started
                    mx.save(str(run_dir / (case['id'] + '.npy')), response.logprobs.astype(mx.float32))
                parts.append(response.text)
                generated.append(response.token)
            text, finish = ''.join(parts), response.finish_reason
            row = {'id': case['id'], 'family': case['family'], 'raw_prompt': source['raw_prompt'], 'prompt_tokens': tokens,
                'generated_tokens': generated, 'response': text, 'finish_reason': finish,
                'grade': grade_generation(text, case, finish, 'answer_only'), 'ttft_seconds': first,
                'response_seconds': time.perf_counter() - started, 'peak_mlx_gib': mx.get_peak_memory() / GIB,
                'peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GIB,
                'first_logprobs_sha256': sha256(run_dir / (case['id'] + '.npy'))}
            output.write(json.dumps(row) + '\n')
            output.flush()
            print(f"{case['id']}: {row['grade']['correct']} / {text!r}", flush=True)
            mx.clear_cache()


def run():
    verify_dependencies()
    spec = json.loads(SPEC.read_text())
    candidate_spec = json.loads((ROOT / 'configs/experiment-014.json').read_text())
    artifact = artifact_reference(candidate_spec)
    paths = {'qwen3_5_2b': verified_model(), 'qwen3_1_7b': verify_artifact(artifact)}
    os.environ.update(environment(offline=True))
    settings, machine = config(), doctor()
    cases = [case for case in load_bank() if case['split'] == 'retention']
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-backend-015')
    run_dir.mkdir(parents=True)
    inputs = list((ROOT / 'core1').glob('*.py')) + [SPEC, BANK, ROOT / spec['reference_report'],
        ROOT / 'artifacts/model-manifest.json', ROOT / candidate_spec['candidate_manifest'],
        ROOT / 'configs/experiment-014.json', ROOT / 'configs/baseline.json', ROOT / 'requirements.lock.txt']
    inputs += list((ROOT / spec['reference_run']).glob('*/responses.jsonl'))
    metadata = {'status': 'running', 'started_at': timestamp(), 'config': settings, 'hardware_before': machine,
        'specification': spec, 'cases': cases, 'candidate_artifact': artifact,
        'input_hashes': {str(p.relative_to(ROOT)): sha256(p) for p in inputs}}
    save(run_dir / 'metadata.json', metadata)
    report = {'status': 'running', 'run': str(run_dir), 'arms': {}, 'comparisons': {}, 'claim': spec['interpretation']}
    results = {}
    print(f'Backend diagnostic: {run_dir}', flush=True)
    try:
        audited = audit(spec, paths, cases)
        save(run_dir / 'audit.json', audited)
        report['audit'] = {'passed': audited['passed'], 'total': audited['total'], 'sha256': sha256(run_dir / 'audit.json')}
        if not audited['passed']:
            raise ValueError('Prompt/output token audit failed; inference not launched')
        print(f"Token audit passed on {audited['total']} saved responses.", flush=True)
        for arm in spec['arms']:
            verify_inputs(metadata)
            name = arm['name']
            child = run_dir / name
            child.mkdir()
            save(child / 'metadata.json', {**metadata, 'arm': arm})
            print(f'Starting {name}', flush=True)
            monitor([sys.executable, '-m', 'core1.backend_diagnostic', '_worker', str(child)], child, settings, machine)
            rows = [json.loads(line) for line in (child / 'responses.jsonl').read_text().splitlines()]
            if [row['id'] for row in rows] != [case['id'] for case in cases]:
                raise ValueError('Incomplete or reordered backend responses')
            results[name] = rows
            samples = json.loads((child / 'resources.json').read_text())
            previous = [json.loads(line) for line in (ROOT / spec['reference_run'] / arm['reference_arm'] / 'responses.jsonl').read_text().splitlines()]
            report['arms'][name] = {'readiness': retention_readiness(rows, cases),
                'reference_comparison': compare_rows(previous, rows), 'truncated': sum(row['finish_reason'] == 'length' for row in rows),
                'peak_mlx_gib': max(row['peak_mlx_gib'] for row in rows), 'peak_rss_gib': max(row['peak_rss_gib'] for row in rows),
                'response_seconds_sum': sum(row['response_seconds'] for row in rows),
                'peak_positive_swap_growth_mib': max(0, max(row['swap_used_mib'] for row in samples) - machine['swap_used_mib']),
                'responses_sha256': sha256(child / 'responses.jsonl')}
            if arm['device'] == 'cpu':
                import numpy as np
                metal_name = arm['model'] + '_metal'
                numerical = []
                for case in cases:
                    filename = case['id'] + '.npy'
                    numerical.append({'id': case['id'], **numerical_difference(
                        np.load(run_dir / metal_name / filename), np.load(child / filename))})
                report['comparisons'][arm['model']] = {'paired': compare_rows(results[metal_name], rows), 'numerical': numerical}
            save(run_dir / 'summary.json', report)
        metadata['status'] = report['status'] = 'complete'
    except BaseException as error:
        metadata.update({'status': 'failed', 'failure': str(error)})
        report.update({'status': 'failed', 'failure': str(error)})
        raise
    finally:
        metadata['finished_at'] = timestamp()
        save(run_dir / 'metadata.json', metadata)
        save(run_dir / 'summary.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['run', '_worker'])
    parser.add_argument('run_dir', nargs='?', type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        run()
    elif args.run_dir:
        worker(args.run_dir)
    else:
        parser.error('_worker requires a run directory')
