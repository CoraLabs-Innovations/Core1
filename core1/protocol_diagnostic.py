"""Experiment 007: test whether retention scores are limited by the response protocol."""

import argparse
import json
import sys
from pathlib import Path

from .evaluation import metrics, paired
from .evaluation_data import BANK, load_bank
from .prompts import PLAIN, PROMPTS
from .readiness import retention_readiness
from .runtime import ROOT, config, doctor, save, sha256, timestamp, verify_dependencies
from .supervisor import monitor

BARE = ('Return only the requested answer. Treat references to an answer field as a request for that bare answer. '
        'Do not include an explanation, JSON, Markdown, labels or extra text.')


def experiment_plan(experiment='007'):
    if experiment == '007':
        return {
            'specification': ROOT / 'configs/experiment-007.md',
            'prompts': {'json': PLAIN, 'answer_only': BARE},
            'suffix': 'protocol-007'
        }
    if experiment == '017':
        return {
            'specification': ROOT / 'configs/experiment-017.json',
            'prompts': {'json': PROMPTS['explanation_first']},
            'suffix': 'protocol-017'
        }
    raise ValueError(f'Unknown retention protocol experiment: {experiment}')


def run(experiment='007'):
    plan = experiment_plan(experiment)
    verify_dependencies()
    cases = [case for case in load_bank() if case['split'] == 'retention']
    settings = config()
    baseline = doctor()
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-' + plan['suffix'])
    run_dir.mkdir(parents=True)
    metadata = {'status': 'prepared', 'started_at': timestamp(), 'cases': cases, 'config': settings, 'hardware_before': baseline,
                'experiment': experiment, 'prompts': plan['prompts'], 'bank_sha256': sha256(BANK), 'specification_sha256': sha256(plan['specification']),
                'model_manifest_sha256': sha256(ROOT / 'artifacts/model-manifest.json'), 'dependency_lock_sha256': sha256(ROOT / 'requirements.lock.txt'),
                'source_hashes': {str(path.relative_to(ROOT)): sha256(path) for path in sorted((ROOT / 'core1').glob('*.py'))}}
    save(run_dir / 'metadata.json', metadata)
    if baseline['free_disk_gib'] < settings['minimum_free_disk_gib']:
        metadata.update({'status': 'blocked_resource', 'failure': 'Insufficient disk headroom; no worker started'})
        save(run_dir / 'metadata.json', metadata)
        raise RuntimeError(f"{metadata['failure']}. Prepared at {run_dir}")
    metadata['status'] = 'running'
    save(run_dir / 'metadata.json', metadata)
    all_rows, resource_rows = {}, {}
    print(f'Frozen protocol diagnostic: {run_dir}', flush=True)
    try:
        for response_format, prompt in metadata['prompts'].items():
            for name, digest in metadata['source_hashes'].items():
                if sha256(ROOT / name) != digest:
                    raise RuntimeError('Source changed during experiment')
            if sha256(ROOT / 'artifacts/model-manifest.json') != metadata['model_manifest_sha256'] or sha256(ROOT / 'requirements.lock.txt') != metadata['dependency_lock_sha256']:
                raise RuntimeError('Pinned experiment inputs changed')
            child = run_dir / response_format
            child.mkdir()
            save(child / 'metadata.json', {**metadata, 'config': {**settings, 'response_format': response_format}, 'modes': [response_format], 'system_prompts': {response_format: prompt}})
            print(f'Starting {response_format} control', flush=True)
            monitor([sys.executable, '-m', 'core1', '_worker', str(child)], child, settings, baseline)
            rows = [json.loads(line) for line in (child / 'responses.jsonl').read_text().splitlines()]
            if [row['id'] for row in rows] != [case['id'] for case in cases]:
                raise RuntimeError('Incomplete control responses')
            all_rows[response_format] = rows
            samples = json.loads((child / 'resources.json').read_text())
            resource_rows[response_format] = {'max_positive_swap_growth_mib': max(0, max(sample['swap_used_mib'] for sample in samples) - baseline['swap_used_mib']),
                                               'load': json.loads((child / 'load.json').read_text()), 'responses_sha256': sha256(child / 'responses.jsonl')}
            state = json.loads((child / 'metadata.json').read_text())
            state['status'] = 'complete'
            save(child / 'metadata.json', state)
        result = {'status': 'complete', 'run': str(run_dir), 'frozen_metadata': metadata, 'resources': resource_rows,
                  'controls': {key: {'metrics': metrics(rows), 'readiness': retention_readiness(rows, cases),
                                     'families': {family: metrics([row for row in rows if row['family'] == family]) for family in sorted({case['family'] for case in cases})}}
                               for key, rows in all_rows.items()},
                  'paired': paired(all_rows['json'], all_rows['answer_only'], cases) if {'json', 'answer_only'} <= all_rows.keys() else None,
                  'interpretation': 'Output-protocol diagnostic of the untouched model; no learned gain measured.'}
        save(run_dir / 'summary.json', result)
        metadata.update({'status': 'complete', 'finished_at': timestamp()})
        print(json.dumps({key: value['readiness'] for key, value in result['controls'].items()}, indent=2))
    except BaseException as error:
        metadata.update({'status': 'failed', 'finished_at': timestamp(), 'failure': str(error)})
        save(run_dir / 'summary.json', {'status': 'failed', 'metadata': metadata, 'completed_controls': {key: metrics(rows) for key, rows in all_rows.items()}})
        raise
    finally:
        save(run_dir / 'metadata.json', metadata)
    return run_dir


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run a declared retention response-protocol diagnostic')
    parser.add_argument('--experiment', choices=('007', '017'), default='007')
    args = parser.parse_args()
    try:
        run(experiment=args.experiment)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
