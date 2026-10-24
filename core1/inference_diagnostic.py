"""Frozen cache/reference and sampling diagnostic on the untouched checkpoint."""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

from .evaluation_data import BANK, load_bank
from .protocol_diagnostic import BARE
from .readiness import retention_readiness
from .responses import grade_generation
from .runtime import GIB, ROOT, config, doctor, save, sha256, timestamp, verified_model, verify_dependencies
from .supervisor import monitor


def sampling_processors(arm, prompt_length, maximum):
    from mlx_lm.sample_utils import make_logits_processors
    # This pinned helper requires an integer, even for the whole history.
    return make_logits_processors(presence_penalty=arm.get('presence_penalty'),
                                  presence_context_size=prompt_length + maximum)


def uncached_generate(model, tokenizer, tokens, maximum):
    import mlx.core as mx
    from .training import selected_logits
    history, generated = list(tokens), []
    first = None
    started = time.perf_counter()
    detokenizer = tokenizer.detokenizer
    detokenizer.reset()
    finish = 'length'
    for _ in range(maximum):
        logits = selected_logits(model, mx.array([history]), mx.array([len(history) - 1]))
        token = int(mx.argmax(logits[0, 0]).item())
        if first is None:
            first = time.perf_counter() - started
        generated.append(token)
        if token in tokenizer.eos_token_ids:
            finish = 'stop'
            break
        history.append(token)
        detokenizer.add_token(token)
        del logits
        mx.clear_cache()
    detokenizer.finalize()
    return detokenizer.text, generated, finish, first


def verify_inputs(metadata):
    for name, digest in metadata['input_hashes'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f'Frozen diagnostic input changed: {name}')


def worker(run_dir):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    metadata = json.loads((run_dir / 'metadata.json').read_text())
    verify_inputs(metadata)
    settings, arm = metadata['config'], metadata['arm']
    mx.set_memory_limit(int(settings['mlx_memory_limit_gib'] * GIB))
    mx.set_cache_limit(128 * 1024 ** 2)
    if metadata.get('model_artifact'):
        from .precision_diagnostic import verify_artifact
        model_path = verify_artifact(metadata['model_artifact'])
    else:
        model_path = verified_model()
    model, tokenizer = load(model_path, trust_remote_code=False)
    with (run_dir / 'responses.jsonl').open('w') as output:
        for case in metadata['cases']:
            mx.random.seed(arm['seed'])
            prompt = tokenizer.apply_chat_template([{'role': 'system', 'content': metadata['prompt']},
                {'role': 'user', 'content': case['prompt']}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            tokens = tokenizer.encode(prompt, add_special_tokens=tokenizer.bos_token is None or not prompt.startswith(tokenizer.bos_token))
            started = time.perf_counter()
            if arm['decoder'] == 'uncached':
                text, generated, finish, first = uncached_generate(model, tokenizer, tokens, settings['max_tokens'])
            else:
                sampler = make_sampler(temp=arm['temperature'], top_p=arm.get('top_p', 0.0), top_k=arm.get('top_k', 0))
                processors = sampling_processors(arm, len(tokens), settings['max_tokens'])
                parts, generated, first = [], [], None
                for response in stream_generate(model, tokenizer, tokens, max_tokens=settings['max_tokens'], sampler=sampler,
                                                logits_processors=processors, prefill_step_size=settings['prefill_step_size']):
                    if first is None:
                        first = time.perf_counter() - started
                    parts.append(response.text)
                    generated.append(response.token)
                text, finish = ''.join(parts), response.finish_reason
            row = {'id': case['id'], 'family': case['family'], 'response': text, 'finish_reason': finish,
                   'generated_tokens': generated, 'prompt_tokens': tokens, 'raw_prompt': prompt,
                   'grade': grade_generation(text, case, finish, 'answer_only'), 'ttft_seconds': first,
                   'response_seconds': time.perf_counter() - started, 'peak_mlx_gib': mx.get_peak_memory() / GIB,
                   'peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GIB}
            output.write(json.dumps(row) + '\n')
            output.flush()
            print(f"{case['id']}: {row['grade']['correct']} / {text!r}", flush=True)
            mx.clear_cache()


def run():
    verify_dependencies()
    spec_path = ROOT / 'configs/experiment-011.json'
    spec = json.loads(spec_path.read_text())
    settings, machine = config(), doctor()
    cases = [row for row in load_bank() if row['split'] == 'retention']
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-inference-011')
    run_dir.mkdir(parents=True)
    inputs = list((ROOT / 'core1').glob('*.py')) + [spec_path, BANK, ROOT / 'configs/baseline.json',
              ROOT / 'requirements.lock.txt', ROOT / 'artifacts/model-manifest.json', ROOT / 'configs/experiment-011-retry.json']
    metadata = {'status': 'running', 'started_at': timestamp(), 'config': settings, 'hardware_before': machine,
                'specification': spec, 'cases': cases, 'prompt': BARE,
                'input_hashes': {str(path.relative_to(ROOT)): sha256(path) for path in inputs}}
    save(run_dir / 'metadata.json', metadata)
    report = {'status': 'running', 'run': str(run_dir), 'arms': {}, 'claim': 'Inference diagnostic only; no weight updates.'}
    rows_by_arm = {}
    print(f'Inference diagnostic: {run_dir}', flush=True)
    try:
        for arm in spec['arms']:
            verify_inputs(metadata)
            child = run_dir / arm['name']
            child.mkdir()
            save(child / 'metadata.json', {**metadata, 'arm': arm})
            print(f"Starting {arm['name']}", flush=True)
            monitor([sys.executable, '-m', 'core1.inference_diagnostic', '_worker', str(child)], child, settings, machine)
            rows = [json.loads(line) for line in (child / 'responses.jsonl').read_text().splitlines()]
            if [row['id'] for row in rows] != [case['id'] for case in cases]:
                raise ValueError('Incomplete or reordered diagnostic responses')
            rows_by_arm[arm['name']] = rows
            samples = json.loads((child / 'resources.json').read_text())
            report['arms'][arm['name']] = {'readiness': retention_readiness(rows, cases),
                'truncated': sum(row['finish_reason'] == 'length' for row in rows),
                'peak_mlx_gib': max(row['peak_mlx_gib'] for row in rows),
                'peak_positive_swap_growth_mib': max(0, max(row['swap_used_mib'] for row in samples) - machine['swap_used_mib']),
                'responses_sha256': sha256(child / 'responses.jsonl')}
            save(run_dir / 'summary.json', report)
        report['greedy_comparison'] = [{'id': left['id'], 'tokens_equal': left['generated_tokens'] == right['generated_tokens'],
            'text_equal': left['response'] == right['response'], 'prompt_equal': left['prompt_tokens'] == right['prompt_tokens']}
            for left, right in zip(rows_by_arm['cached_greedy'], rows_by_arm['uncached_greedy'])]
        report['sampled_all_seeds_ready'] = all(report['arms'][f'sampled_{seed}']['readiness']['evaluable'] for seed in (17, 29, 43))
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
