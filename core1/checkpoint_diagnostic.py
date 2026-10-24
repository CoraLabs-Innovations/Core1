"""Frozen small-checkpoint screening with the existing inference worker and guards."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

from .evaluation_data import BANK, load_bank
from .inference_diagnostic import verify_inputs
from .precision_diagnostic import artifact_reference, verify_artifact
from .protocol_diagnostic import BARE
from .readiness import retention_readiness
from .runtime import GIB, ROOT, config, doctor, environment, save, sha256, timestamp, verified_model, verify_dependencies
from .supervisor import monitor

SPEC = ROOT / 'configs/experiment-014.json'


def parameter_count(cfg):
    if cfg['model_type'] != 'qwen3' or cfg.get('attention_bias') or cfg.get('qkv_bias'):
        raise ValueError('Expected bias-free dense Qwen3 configuration')
    d, v, h = cfg['hidden_size'], cfg['vocab_size'], cfg['head_dim']
    layer = (2 * d * h * (cfg['num_attention_heads'] + cfg['num_key_value_heads'])
             + 3 * d * cfg['intermediate_size'] + 2 * d + 2 * h)
    return v * d * (1 if cfg['tie_word_embeddings'] else 2) + d + cfg['num_hidden_layers'] * layer


def check_candidate(path, spec):
    cfg = json.loads((path / 'config.json').read_text())
    count = parameter_count(cfg)
    if count != spec['candidate_parameter_count'] or count > spec['maximum_parameters']:
        raise ValueError('Candidate parameter count exceeds or differs from declaration')
    if any(cfg.get(key, {}).get('bits') != 4 for key in ('quantization', 'quantization_config')):
        raise ValueError('Expected 4-bit candidate')
    return count


def check_template(tokenizer):
    messages = [{'role': 'system', 'content': BARE}, {'role': 'user', 'content': 'Template compatibility check.'}]
    enabled = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    disabled = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if enabled == disabled or not disabled.endswith('<think>\n\n</think>\n\n'):
        raise ValueError('Candidate template does not implement declared non-thinking mode')


def fetch():
    verify_dependencies()
    spec = json.loads(SPEC.read_text())
    destination = ROOT / spec['candidate_manifest']
    if destination.exists():
        check_candidate(verify_artifact(artifact_reference(spec)), spec)
        print('Pinned candidate already verified.')
        return
    os.environ.update(environment())
    from huggingface_hub import HfApi, snapshot_download
    identity = spec['candidate']
    info = HfApi(token=False).model_info(identity['model_id'], revision=identity['revision'], files_metadata=True)
    if info.sha != identity['revision']:
        raise ValueError('Candidate revision mismatch')
    files = [f for f in info.siblings if f.rfilename.endswith(('.json', '.jinja', '.safetensors'))
             or f.rfilename in ('README.md', 'LICENSE', 'merges.txt')]
    size = sum(f.size or 0 for f in files)
    if shutil.disk_usage(ROOT).free - size < config()['minimum_free_disk_gib'] * GIB:
        raise RuntimeError('Insufficient disk headroom for candidate')
    print(f'Downloading pinned 1.7B candidate: {size / GIB:.2f} GiB', flush=True)
    path = Path(snapshot_download(identity['model_id'], revision=identity['revision'], cache_dir=ROOT / 'artifacts/hub',
        allow_patterns=[f.rfilename for f in files], token=False, max_workers=2))
    hashes = {}
    for item in files:
        digest = sha256(path / item.rfilename)
        if item.lfs and digest != item.lfs.sha256:
            raise ValueError(f'Upstream hash mismatch: {item.rfilename}')
        hashes[item.rfilename] = {'sha256': digest, 'bytes': (path / item.rfilename).stat().st_size}
    if hashes['model.safetensors']['sha256'] != spec['candidate_weight_sha256']:
        raise ValueError('Candidate weight hash differs from declaration')
    count = check_candidate(path, spec)
    save(destination, {**identity, 'snapshot': str(path.relative_to(ROOT)), 'downloaded_at': timestamp(),
        'files': hashes, 'parameter_count': count, 'specification_sha256': sha256(SPEC),
        'license': 'apache-2.0 per conversion card; attribution review required before release',
        'provenance_limit': 'Conversion names Qwen/Qwen3-1.7B; original upstream revision unspecified. Candidate only.'})
    print(f'Verified candidate: {destination}', flush=True)


def compare_rows(left, right):
    ids = [row['id'] for row in left]
    if not ids or len(ids) != len(set(ids)) or ids != [row['id'] for row in right]:
        raise ValueError('Incomplete, duplicated or reordered paired cases')
    return {'wins': [b['id'] for a, b in zip(left, right) if not a['grade']['correct'] and b['grade']['correct']],
        'losses': [b['id'] for a, b in zip(left, right) if a['grade']['correct'] and not b['grade']['correct']],
        'identical_prompt_tokens': sum(a['prompt_tokens'] == b['prompt_tokens'] for a, b in zip(left, right)),
        'identical_generated_tokens': sum(a['generated_tokens'] == b['generated_tokens'] for a, b in zip(left, right))}


def run():
    verify_dependencies()
    verified_model()
    spec = json.loads(SPEC.read_text())
    artifact = artifact_reference(spec)
    path = verify_artifact(artifact)
    count = check_candidate(path, spec)
    os.environ.update(environment(offline=True))
    from mlx_lm.utils import load_tokenizer
    check_template(load_tokenizer(path, {'trust_remote_code': False}))
    settings, machine = config(), doctor()
    cases = [case for case in load_bank() if case['split'] == 'retention']
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-checkpoint-014')
    run_dir.mkdir(parents=True)
    paths = list((ROOT / 'core1').glob('*.py')) + [SPEC, BANK, ROOT / spec['candidate_manifest'],
        ROOT / 'artifacts/model-manifest.json', ROOT / 'configs/baseline.json', ROOT / 'requirements.lock.txt']
    metadata = {'status': 'running', 'started_at': timestamp(), 'config': settings, 'hardware_before': machine,
        'cases': cases, 'prompt': BARE, 'specification': spec, 'candidate_artifact': artifact,
        'candidate_parameter_count': count, 'input_hashes': {str(p.relative_to(ROOT)): sha256(p) for p in paths}}
    save(run_dir / 'metadata.json', metadata)
    report = {'status': 'running', 'run': str(run_dir), 'arms': {}, 'primary_gate_passed': False,
        'secondary_gate_passed': False, 'claim': spec['interpretation']}
    results = {}
    print(f'Checkpoint screening: {run_dir}', flush=True)
    try:
        for arm in spec['arms']:
            verify_inputs(metadata)
            name = arm['name']
            child = run_dir / name
            child.mkdir()
            save(child / 'metadata.json', {**metadata, 'arm': arm,
                'model_artifact': artifact if arm['candidate'] else None})
            print(f'Starting {name}', flush=True)
            monitor([sys.executable, '-m', 'core1.inference_diagnostic', '_worker', str(child)], child, settings, machine)
            rows = [json.loads(line) for line in (child / 'responses.jsonl').read_text().splitlines()]
            if [row['id'] for row in rows] != [case['id'] for case in cases]:
                raise ValueError('Incomplete or reordered checkpoint responses')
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
        repeat = compare_rows(results['candidate_greedy'], results['candidate_greedy_repeat'])
        report['greedy_repeat'] = repeat
        report['candidate_vs_original'] = compare_rows(results['original_greedy'], results['candidate_greedy'])
        report['primary_gate_passed'] = (all(report['arms'][name]['readiness']['evaluable']
            for name in ('candidate_greedy', 'candidate_greedy_repeat')) and
            repeat['identical_prompt_tokens'] == repeat['identical_generated_tokens'] == len(cases))
        report['secondary_gate_passed'] = all(report['arms'][f'candidate_sampled_{seed}']['readiness']['evaluable'] for seed in (17, 29, 43))
        report['status'] = metadata['status'] = 'complete'
    except BaseException as error:
        report.update({'status': 'failed', 'failure': str(error)})
        metadata.update({'status': 'failed', 'failure': str(error)})
        raise
    finally:
        metadata['finished_at'] = timestamp()
        save(run_dir / 'metadata.json', metadata)
        save(run_dir / 'summary.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['fetch', 'run'])
    args = parser.parse_args()
    fetch() if args.command == 'fetch' else run()
