"""Same-weight comparison of MLX LM and MLX VLM text implementations."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace
import zipfile

from .evaluation_data import BANK, load_bank
from .inference_diagnostic import verify_inputs
from .protocol_diagnostic import BARE
from .readiness import retention_readiness
from .responses import grade_generation
from .runtime import GIB, ROOT, config, doctor, save, sha256, timestamp, verified_model, verify_dependencies
from .supervisor import monitor

SPEC = ROOT / 'configs/experiment-013.json'


def runtime_files(directory):
    return {str(path.relative_to(directory)): sha256(path)
            for path in sorted(directory.rglob('*')) if path.is_file()
            and '__pycache__' not in path.parts and path.suffix != '.pyc'}


def freeze_runtime():
    spec = json.loads(SPEC.read_text())['runtime']
    directory, wheel = ROOT / spec['directory'], ROOT / spec['wheel']
    if sha256(wheel) != spec['wheel_sha256']:
        raise ValueError('Runtime wheel does not match declared hash')
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith('mlx_vlm/') and not name.endswith('/'):
                if (directory / name).read_bytes() != archive.read(name):
                    raise ValueError(f'Installed runtime differs from wheel: {name}')
    versions = {dist.metadata['Name'].lower().replace('_', '-'): dist.version
                for dist in importlib.metadata.distributions(path=[str(directory)])}
    expected = {spec['package']: spec['version'], **spec['support_packages']}
    if versions != expected:
        raise ValueError(f'Unexpected isolated runtime packages: {versions}')
    manifest = {'wheel_sha256': spec['wheel_sha256'], 'versions': versions,
                'files': runtime_files(directory)}
    path = ROOT / spec['manifest']
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Refusing to replace a different runtime manifest')
    save(path, manifest)
    print(f'Frozen isolated runtime: {path}', flush=True)


def activate_runtime():
    spec = json.loads(SPEC.read_text())['runtime']
    directory = ROOT / spec['directory']
    manifest = json.loads((ROOT / spec['manifest']).read_text())
    if manifest['wheel_sha256'] != spec['wheel_sha256'] or runtime_files(directory) != manifest['files']:
        raise ValueError('Isolated runtime changed after freezing')
    # Only this diagnostic worker sees the additional packages.
    sys.path.insert(0, str(directory))


def text_weights(weights):
    selected = {key: value for key, value in weights.items() if key.startswith('language_model.')}
    if not selected or len(selected) + sum(key.startswith('vision_tower.') for key in weights) != len(weights):
        raise ValueError('Unexpected checkpoint namespaces')
    return selected


def prepare_vlm_model(raw_config, weights):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_vlm.models.qwen3_5.config import ModelConfig
    from mlx_vlm.models.qwen3_5.language import LanguageModel
    from mlx_vlm.models.qwen3_5.qwen3_5 import Model
    model_config = ModelConfig.from_dict(raw_config)
    selected = text_weights(weights)
    sanitized = Model.sanitize(SimpleNamespace(config=model_config), selected.copy())
    if set(sanitized) != set(selected) or any(sanitized[key] is not value for key, value in selected.items()):
        raise ValueError('Native sanitizer would transform the pinned text tensors')
    selected = {key.removeprefix('language_model.'): value for key, value in selected.items()}
    model = LanguageModel(model_config.text_config, model_config)
    quant = raw_config['quantization']
    if set(quant) != {'bits', 'group_size', 'mode'}:
        raise ValueError('This diagnostic requires uniform declared quantization')
    nn.quantize(model, **quant, class_predicate=lambda path, module: path + '.scales' in selected)
    model.load_weights(list(selected.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    parameters = dict(tree_flatten(model.parameters()))
    if set(parameters) != set(selected):
        raise ValueError('Loaded parameter names do not match text checkpoint')
    return model, {'text_tensor_count': len(selected), 'strict_load': True,
                   'native_sanitizer_changed_tensors': False}


def vlm_generate(model, tokenizer, tokens, maximum, prefill):
    import mlx.core as mx
    cache = model.make_cache()
    model._position_ids = model._rope_deltas = None
    started, first = time.perf_counter(), None
    remaining = list(tokens)
    while len(remaining) > prefill:
        model(mx.array([remaining[:prefill]]), cache=cache, skip_logits=True)
        mx.eval([entry.state for entry in cache])
        remaining = remaining[prefill:]
        mx.clear_cache()
    inputs = mx.array([remaining])
    detokenizer = tokenizer.detokenizer
    detokenizer.reset()
    generated, finish = [], 'length'
    for _ in range(maximum):
        output = model(inputs, cache=cache)
        token = int(mx.argmax(output.logits[0, -1]).item())
        mx.eval([entry.state for entry in cache])
        if first is None:
            first = time.perf_counter() - started
        generated.append(token)
        if token in tokenizer.eos_token_ids:
            finish = 'stop'
            break
        detokenizer.add_token(token)
        inputs = mx.array([[token]])
        del output
        mx.clear_cache()
    detokenizer.finalize()
    return detokenizer.text, generated, finish, first


def worker(run_dir):
    metadata = json.loads((run_dir / 'metadata.json').read_text())
    verify_inputs(metadata)
    verify_dependencies()
    activate_runtime()
    import mlx.core as mx
    from mlx_lm.utils import load_config, load_tokenizer
    settings = metadata['config']
    mx.set_memory_limit(int(settings['mlx_memory_limit_gib'] * GIB))
    mx.set_cache_limit(128 * 1024 ** 2)
    model_path = verified_model()
    model, loading = prepare_vlm_model(json.loads((model_path / 'config.json').read_text()),
                                       mx.load(str(model_path / 'model.safetensors')))
    tokenizer = load_tokenizer(model_path, {'trust_remote_code': False},
                               eos_token_ids=load_config(model_path).get('eos_token_id'))
    loading['eos_token_ids'] = sorted(tokenizer.eos_token_ids)
    save(run_dir / 'loading.json', loading)
    with (run_dir / 'responses.jsonl').open('w') as output:
        for case in metadata['cases']:
            mx.random.seed(17)
            prompt = tokenizer.apply_chat_template([{'role': 'system', 'content': metadata['prompt']},
                {'role': 'user', 'content': case['prompt']}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            tokens = tokenizer.encode(prompt, add_special_tokens=tokenizer.bos_token is None or not prompt.startswith(tokenizer.bos_token))
            started = time.perf_counter()
            text, generated, finish, first = vlm_generate(model, tokenizer, tokens, settings['max_tokens'], settings['prefill_step_size'])
            row = {'id': case['id'], 'family': case['family'], 'response': text, 'finish_reason': finish,
                'generated_tokens': generated, 'prompt_tokens': tokens, 'raw_prompt': prompt,
                'grade': grade_generation(text, case, finish, 'answer_only'), 'ttft_seconds': first,
                'response_seconds': time.perf_counter() - started, 'peak_mlx_gib': mx.get_peak_memory() / GIB,
                'peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GIB}
            output.write(json.dumps(row) + '\n')
            output.flush()
            print(f"{case['id']}: {row['grade']['correct']} / {text!r}", flush=True)
            mx.clear_cache()


def paired_results(left, right):
    if [row['id'] for row in left] != [row['id'] for row in right] or not left:
        raise ValueError('Incomplete or reordered paired responses')
    if any(a['prompt_tokens'] != b['prompt_tokens'] for a, b in zip(left, right)):
        raise ValueError('Comparison prompt tokens differ')
    return {'identical_generated_tokens': sum(a['generated_tokens'] == b['generated_tokens'] for a, b in zip(left, right)),
            'identical_text': sum(a['response'] == b['response'] for a, b in zip(left, right)),
            'wins': [b['id'] for a, b in zip(left, right) if not a['grade']['correct'] and b['grade']['correct']],
            'losses': [b['id'] for a, b in zip(left, right) if a['grade']['correct'] and not b['grade']['correct']],
            'all_prompt_tokens_equal': True}


def run():
    verify_dependencies()
    verified_model()
    spec = json.loads(SPEC.read_text())
    runtime_manifest = ROOT / spec['runtime']['manifest']
    if runtime_files(ROOT / spec['runtime']['directory']) != json.loads(runtime_manifest.read_text())['files']:
        raise ValueError('Isolated runtime differs from manifest')
    settings, machine = config(), doctor()
    cases = [case for case in load_bank() if case['split'] == 'retention']
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-implementation-013')
    run_dir.mkdir(parents=True)
    paths = list((ROOT / 'core1').glob('*.py')) + [SPEC, BANK, runtime_manifest,
        ROOT / 'artifacts/model-manifest.json', ROOT / 'configs/baseline.json', ROOT / 'requirements.lock.txt']
    metadata = {'status': 'running', 'started_at': timestamp(), 'config': settings, 'hardware_before': machine,
        'specification': spec, 'cases': cases, 'prompt': BARE,
        'input_hashes': {str(path.relative_to(ROOT)): sha256(path) for path in paths}}
    save(run_dir / 'metadata.json', metadata)
    report = {'status': 'running', 'run': str(run_dir), 'arms': {}, 'claim': spec['interpretation']}
    results = {}
    print(f'Implementation comparison: {run_dir}', flush=True)
    try:
        for name in spec['arms']:
            verify_inputs(metadata)
            child = run_dir / name
            child.mkdir()
            save(child / 'metadata.json', {**metadata, 'arm': {'name': name, 'decoder': 'stream', 'temperature': 0.0, 'seed': 17}})
            module = 'core1.inference_diagnostic' if name == 'mlx_lm_greedy' else 'core1.implementation_diagnostic'
            print(f'Starting {name}', flush=True)
            monitor([sys.executable, '-m', module, '_worker', str(child)], child, settings, machine)
            rows = [json.loads(line) for line in (child / 'responses.jsonl').read_text().splitlines()]
            if [row['id'] for row in rows] != [case['id'] for case in cases]:
                raise ValueError('Incomplete or reordered comparison responses')
            results[name] = rows
            samples = json.loads((child / 'resources.json').read_text())
            report['arms'][name] = {'readiness': retention_readiness(rows, cases),
                'truncated': sum(row['finish_reason'] == 'length' for row in rows),
                'peak_mlx_gib': max(row['peak_mlx_gib'] for row in rows),
                'peak_rss_gib': max(row['peak_rss_gib'] for row in rows),
                'total_response_seconds': sum(row['response_seconds'] for row in rows),
                'peak_positive_swap_growth_mib': max(0, max(row['swap_used_mib'] for row in samples) - machine['swap_used_mib']),
                'responses_sha256': sha256(child / 'responses.jsonl')}
            save(run_dir / 'summary.json', report)
        report['paired'] = paired_results(results['mlx_lm_greedy'], results['mlx_vlm_greedy'])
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
    parser.add_argument('command', choices=['freeze-runtime', 'run', '_worker'])
    parser.add_argument('run_dir', nargs='?', type=Path)
    args = parser.parse_args()
    if args.command == 'freeze-runtime':
        freeze_runtime()
    elif args.command == 'run':
        run()
    elif args.run_dir:
        worker(args.run_dir)
    else:
        parser.error('_worker requires a run directory')
