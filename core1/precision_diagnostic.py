"""Separately pinned higher-precision control, never replacing the baseline manifest."""

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys

from .evaluation_data import BANK, load_bank
from .inference_diagnostic import verify_inputs
from .protocol_diagnostic import BARE
from .readiness import retention_readiness
from .runtime import GIB, ROOT, config, doctor, environment, save, sha256, timestamp, verified_model, verify_dependencies
from .supervisor import monitor

SPEC = ROOT / 'configs/experiment-012.json'


def verify_artifact(artifact):
    manifest_path = ROOT / artifact['manifest']
    if sha256(manifest_path) != artifact['manifest_sha256']:
        raise ValueError('Comparison manifest changed')
    manifest = json.loads(manifest_path.read_text())
    if any(manifest[key] != artifact[key] for key in ('model_id', 'revision')):
        raise ValueError('Comparison model identity mismatch')
    if manifest['files']['model.safetensors']['sha256'] != artifact['weight_sha256']:
        raise ValueError('Comparison weights differ from the declared experiment hash')
    path = ROOT / manifest['snapshot']
    for name, record in manifest['files'].items():
        if sha256(path / name) != record['sha256']:
            raise ValueError(f'Comparison artifact changed: {name}')
    return path


def check_compatibility(base_manifest, candidate_manifest, base_config, candidate_config):
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'vocab.json'):
        if base_manifest['files'][name]['sha256'] != candidate_manifest['files'][name]['sha256']:
            raise ValueError(f'Incompatible comparison tokenizer: {name}')
    if candidate_config.get('quantization', {}).get('bits') != 8 or candidate_config.get('quantization_config', {}).get('bits') != 8:
        raise ValueError('Expected an 8-bit comparison checkpoint')
    configs = [copy.deepcopy(value) for value in (base_config, candidate_config)]
    for value in configs:
        value.pop('quantization', None)
        value.pop('quantization_config', None)
    if configs[0] != configs[1]:
        raise ValueError('Model architecture/configuration differs beyond quantization')


def artifact_reference(spec):
    return {**spec['candidate'], 'manifest': spec['candidate_manifest'],
            'weight_sha256': spec['candidate_weight_sha256'],
            'manifest_sha256': sha256(ROOT / spec['candidate_manifest'])}


def fetch():
    verify_dependencies()
    spec = json.loads(SPEC.read_text())
    manifest_path = ROOT / spec['candidate_manifest']
    if manifest_path.exists():
        verify_artifact(artifact_reference(spec))
        print('Pinned 8-bit candidate already downloaded and verified.')
        return
    os.environ.update(environment())
    from huggingface_hub import HfApi, snapshot_download
    candidate = spec['candidate']
    info = HfApi(token=False).model_info(candidate['model_id'], revision=candidate['revision'], files_metadata=True)
    if info.sha != candidate['revision']:
        raise ValueError('Comparison revision mismatch')
    files = [item for item in info.siblings if item.rfilename.endswith(('.json', '.jinja', '.safetensors')) or item.rfilename == 'README.md']
    size = sum(item.size or 0 for item in files)
    if shutil.disk_usage(ROOT).free - size < config()['minimum_free_disk_gib'] * GIB:
        raise RuntimeError('Insufficient disk headroom for comparison download')
    print(f'Downloading pinned 8-bit control: {size / GIB:.2f} GiB', flush=True)
    snapshot = Path(snapshot_download(candidate['model_id'], revision=candidate['revision'], cache_dir=ROOT / 'artifacts/hub',
        allow_patterns=[item.rfilename for item in files], token=False, max_workers=2))
    hashes = {}
    for item in files:
        digest = sha256(snapshot / item.rfilename)
        if item.lfs and digest != item.lfs.sha256:
            raise ValueError(f'Upstream comparison hash mismatch: {item.rfilename}')
        hashes[item.rfilename] = {'sha256': digest, 'bytes': (snapshot / item.rfilename).stat().st_size}
    if hashes['model.safetensors']['sha256'] != spec['candidate_weight_sha256']:
        raise ValueError('Comparison weights differ from declared hash')
    save(manifest_path, {**candidate, 'snapshot': str(snapshot.relative_to(ROOT)), 'downloaded_at': timestamp(),
        'specification_sha256': sha256(SPEC), 'files': hashes,
        'provenance_limit': 'Community conversion; original upstream revision unspecified. Diagnostic candidate only.'})
    print(f'Verified comparison manifest: {manifest_path}', flush=True)


def run():
    verify_dependencies()
    spec = json.loads(SPEC.read_text())
    artifact = artifact_reference(spec)
    candidate_path, base_path = verify_artifact(artifact), verified_model()
    candidate_manifest = json.loads((ROOT / artifact['manifest']).read_text())
    base_manifest = json.loads((ROOT / 'artifacts/model-manifest.json').read_text())
    check_compatibility(base_manifest, candidate_manifest,
                        json.loads((base_path / 'config.json').read_text()), json.loads((candidate_path / 'config.json').read_text()))
    settings, machine = config(), doctor()
    cases = [case for case in load_bank() if case['split'] == 'retention']
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-precision-012')
    run_dir.mkdir(parents=True)
    paths = list((ROOT / 'core1').glob('*.py')) + [SPEC, BANK, ROOT / artifact['manifest'],
             ROOT / 'artifacts/model-manifest.json', ROOT / 'configs/baseline.json', ROOT / 'requirements.lock.txt']
    metadata = {'status': 'running', 'started_at': timestamp(), 'config': settings, 'hardware_before': machine,
        'cases': cases, 'prompt': BARE, 'specification': spec, 'comparison_artifact': artifact,
        'input_hashes': {str(path.relative_to(ROOT)): sha256(path) for path in paths}}
    save(run_dir / 'metadata.json', metadata)
    report = {'status': 'running', 'run': str(run_dir), 'arms': {}, 'claim': 'Precision control only; no weight updates or baseline replacement.'}
    results = {}
    print(f'Precision comparison: {run_dir}', flush=True)
    try:
        for name in spec['arms']:
            verify_inputs(metadata)
            child = run_dir / name
            child.mkdir()
            arm = {'name': name, 'decoder': 'stream', 'temperature': 0.0, 'seed': 17}
            save(child / 'metadata.json', {**metadata, 'arm': arm, 'model_artifact': artifact if name == '8bit_greedy' else None})
            print(f'Starting {name}', flush=True)
            monitor([sys.executable, '-m', 'core1.inference_diagnostic', '_worker', str(child)], child, settings, machine)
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
        comparisons = list(zip(results['4bit_greedy'], results['8bit_greedy']))
        if not all(before['prompt_tokens'] == after['prompt_tokens'] for before, after in comparisons):
            raise ValueError('Comparison prompt tokenization differs')
        report['paired'] = {'wins': [b['id'] for a, b in comparisons if not a['grade']['correct'] and b['grade']['correct']],
            'losses': [b['id'] for a, b in comparisons if a['grade']['correct'] and not b['grade']['correct']],
            'identical_generated_tokens': sum(a['generated_tokens'] == b['generated_tokens'] for a, b in comparisons)}
        report['status'] = metadata['status'] = 'complete'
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
    parser.add_argument('command', choices=['fetch', 'run'])
    args = parser.parse_args()
    fetch() if args.command == 'fetch' else run()
