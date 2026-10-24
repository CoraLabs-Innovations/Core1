"""Prepared and hash-bound experiment 006, using complete approved tool trajectories."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from .runtime import ROOT, config, doctor, environment, save, sha256, timestamp, verified_model, verify_dependencies
from .seed_data import REVIEW_PATH, approved_rows, content_hash, load_candidates, training_sample, validate_candidates
from .supervision import render_example, validate_spans
from .supervisor import monitor

BINDING_FIELDS = ('config', 'parameters', 'examples_sha256', 'model_manifest_sha256', 'dependency_lock_sha256',
                  'review_ledger_sha256', 'candidate_hashes', 'source_hashes', 'specification_sha256', 'selected_ids', 'planned_trained_ids', 'checkpoint')


def binding(metadata):
    value = {key: metadata[key] for key in BINDING_FIELDS}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def update_order(rows, lengths):
    groups = [[row for row in rows if row['category'] == 'execution' and row['specification']['approval_required'] == approval] for approval in (False, True)]
    longest = [min(group, key=lambda row: (-lengths[row['id']], row['id'])) for group in groups]
    other = [min((row for row in group if row['id'] != first['id']), key=lambda row: row['id']) for group, first in zip(groups, longest)]
    first_ids = [row['id'] for row in longest + other]
    return first_ids + [row['id'] for row in rows if row['id'] not in first_ids]


def verify_plan(run_dir, metadata):
    if binding(metadata) != metadata['training_binding']:
        raise ValueError('Training plan binding changed')
    if Path(metadata['checkpoint']) != ROOT / 'artifacts/adapters' / run_dir.name:
        raise ValueError('Prepared checkpoint destination must belong to this run')
    checks = [(run_dir / 'examples.json', 'examples_sha256'), (ROOT / 'artifacts/model-manifest.json', 'model_manifest_sha256'),
              (ROOT / 'requirements.lock.txt', 'dependency_lock_sha256'), (REVIEW_PATH, 'review_ledger_sha256'),
              (ROOT / ('configs/experiment-010.json' if metadata['parameters'].get('loss_projection') == 'selected' else 'configs/experiment-006.md'), 'specification_sha256')]
    for path, field in checks:
        if sha256(path) != metadata[field]:
            raise ValueError(f'Prepared input changed: {field}')
    for name, digest in metadata['source_hashes'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f'Prepared source changed: {name}; prepare a fresh plan')
    if config() != metadata['config']:
        raise ValueError('Baseline configuration changed')
    rows = load_candidates()
    validate_candidates(rows)
    approved = approved_rows(rows, json.loads(REVIEW_PATH.read_text()))
    if {row['id']: content_hash(row) for row in approved} != metadata['candidate_hashes']:
        raise ValueError('Prepared candidate approvals changed')
    examples = json.loads((run_dir / 'examples.json').read_text())
    if [sample['id'] for sample in examples] != metadata['selected_ids']:
        raise ValueError('Prepared sample order changed')
    for sample in examples:
        validate_spans(sample['tokens'], sample['assistant_spans'])
        if len(sample['tokens']) > metadata['parameters']['max_seq_length']:
            raise ValueError('Prepared transcript exceeds context cap')


def prepare(selected_projection=False):
    verify_dependencies()
    rows = load_candidates()
    validate_candidates(rows)
    approved = approved_rows(rows, json.loads(REVIEW_PATH.read_text()))
    if len(approved) != 30:
        raise RuntimeError('All thirty original records require current human acceptance')
    os.environ.update(environment(offline=True))
    from transformers import AutoTokenizer
    model_path = verified_model()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    samples, coverage = {}, []
    for row in approved:
        messages = training_sample(row)['messages']
        sample = render_example(tokenizer, messages, row['id'])
        if len(sample['tokens']) > 384:
            raise RuntimeError(f"Complete transcript exceeds 384 tokens: {row['id']}")
        tool_turns = sum(turn['kind'] == 'tool_call' for turn in sample['supervised_turns'])
        if tool_turns != len(row.get('target_actions', [])):
            raise RuntimeError('Tool-call supervision coverage mismatch')
        samples[row['id']] = sample
        coverage.append({'id': row['id'], 'category': row['category'], 'transcript_tokens': len(sample['tokens']),
                         'supervised_tokens': sum(end - start for start, end in sample['assistant_spans']),
                         'assistant_turns': len(sample['assistant_spans']), 'tool_call_turns': tool_turns,
                         'decoded_targets': [tokenizer.decode(sample['tokens'][start:end]) for start, end in sample['assistant_spans']]})
    order = update_order(approved, {key: len(sample['tokens']) for key, sample in samples.items()})
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-trajectory-006')
    run_dir.mkdir(parents=True)
    save(run_dir / 'examples.json', [samples[key] for key in order])
    save(run_dir / 'coverage.json', coverage)
    parameters = {'num_layers': 1, 'fine_tune_type': 'lora', 'lora_parameters': {'rank': 2, 'scale': 4.0, 'dropout': 0.0, 'keys': ['self_attn.v_proj']},
                  'learning_rate': 1e-5, 'max_seq_length': 384, 'seed': 17, 'loss_mask_version': 'all-assistant-v1'}
    if selected_projection:
        parameters['loss_projection'] = 'selected'
    metadata = {'kind': 'trajectory_feasibility', 'started_at': timestamp(), 'status': 'prepared', 'config': config(), 'parameters': parameters,
                'checkpoint': str(ROOT / 'artifacts/adapters' / run_dir.name), 'selected_ids': order, 'planned_trained_ids': order[:4],
                'examples_sha256': sha256(run_dir / 'examples.json'), 'review_ledger_sha256': sha256(REVIEW_PATH),
                'model_manifest_sha256': sha256(ROOT / 'artifacts/model-manifest.json'), 'dependency_lock_sha256': sha256(ROOT / 'requirements.lock.txt'),
                'candidate_hashes': {row['id']: content_hash(row) for row in approved}, 'specification_sha256': sha256(ROOT / ('configs/experiment-010.json' if selected_projection else 'configs/experiment-006.md')),
                'source_hashes': {str(path.relative_to(ROOT)): sha256(path) for path in sorted((ROOT / 'core1').glob('*.py'))}}
    metadata['training_binding'] = binding(metadata)
    save(run_dir / 'metadata.json', metadata)
    save(run_dir / 'preparation.json', {'status': 'prepared', 'run': str(run_dir), 'records': len(samples), 'max_transcript_tokens': max(len(sample['tokens']) for sample in samples.values()),
                                      'execution_records': sum(row['category'] == 'execution' for row in approved), 'tool_call_turns': sum(row['tool_call_turns'] for row in coverage),
                                      'planned_trained_ids': order[:4], 'coverage_sha256': sha256(run_dir / 'coverage.json'), 'training_binding': metadata['training_binding']})
    print(json.dumps(json.loads((run_dir / 'preparation.json').read_text()), indent=2), flush=True)
    return run_dir


def train(run_dir):
    verify_dependencies()
    metadata = json.loads((run_dir / 'metadata.json').read_text())
    if metadata['status'] not in ('prepared', 'blocked_resource'):
        raise ValueError('Only an untouched prepared plan can be launched; partial/finished runs remain immutable')
    verify_plan(run_dir, metadata)
    if Path(metadata['checkpoint']).exists():
        raise ValueError('Refusing to overwrite an existing checkpoint; prepare a new plan')
    baseline = doctor()
    if baseline['free_disk_gib'] < metadata['config']['minimum_free_disk_gib']:
        metadata.update({'status': 'blocked_resource', 'hardware_before': baseline, 'failure': 'Insufficient disk headroom; no worker started'})
        save(run_dir / 'metadata.json', metadata)
        raise RuntimeError(metadata['failure'])
    metadata.update({'status': 'running', 'hardware_before': baseline, 'failure': None})
    save(run_dir / 'metadata.json', metadata)
    phases = []
    try:
        for phase, updates in (('initial', 2), ('resume', 2)):
            verify_plan(run_dir, metadata)
            child = run_dir / phase
            child.mkdir()
            save(child / 'metadata.json', {**metadata, 'phase': phase, 'updates': updates, 'hardware_before_phase': doctor()})
            print(f'Training {phase}: {updates} complete-trajectory updates', flush=True)
            monitor([sys.executable, '-m', 'core1', '_train_worker', str(child)], child, metadata['config'], baseline)
            result = json.loads((child / 'result.json').read_text())
            samples = json.loads((child / 'resources.json').read_text())
            phases.append({'phase': phase, 'result': result, 'max_positive_swap_growth_mib': max(0, max(sample['swap_used_mib'] for sample in samples) - baseline['swap_used_mib'])})
            state = json.loads((child / 'metadata.json').read_text())
            state['status'] = 'complete'
            save(child / 'metadata.json', state)
        if phases[0]['result']['adapter_sha256'] == phases[1]['result']['adapter_sha256']:
            raise RuntimeError('Resumed updates did not change the adapter')
        trained = [item['record'] for phase in phases for item in phase['result']['history']]
        if trained != metadata['planned_trained_ids']:
            raise RuntimeError('Actual trained records differ from the declared smoke order')
        metadata.update({'status': 'complete', 'finished_at': timestamp()})
        report = {'status': 'complete', 'run': str(run_dir), 'metadata': metadata, 'phases': phases, 'actual_trained_ids': trained,
                  'prepared_records': len(metadata['selected_ids']), 'capability_evaluation': 'not performed; mechanics feasibility only'}
        save(run_dir / 'summary.json', report)
        save(Path(metadata['checkpoint']) / 'provenance.json', {**metadata, 'base_model_id': metadata['config']['model_id'], 'base_revision': metadata['config']['revision'], 'phases': [phase['result'] for phase in phases]})
        print(json.dumps({'status': 'complete', 'run': str(run_dir), 'actual_trained_ids': trained, 'peak_mlx_gib': max(phase['result']['peak_mlx_gib'] for phase in phases)}, indent=2))
    except BaseException as error:
        metadata.update({'status': 'failed', 'finished_at': timestamp(), 'failure': str(error)})
        save(run_dir / 'summary.json', {'status': 'failed', 'metadata': metadata, 'completed_phases': phases, 'capability_evaluation': 'not performed'})
        raise
    finally:
        save(run_dir / 'metadata.json', metadata)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare or run experiment 006 with complete approved tool trajectories')
    parser.add_argument('command', choices=['prepare', 'train'])
    parser.add_argument('run_dir', nargs='?', type=Path)
    parser.add_argument('--selected-projection', action='store_true', help='Prepare experiment 010 with supervised-position projection')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            prepare(selected_projection=args.selected_projection)
        elif args.run_dir:
            if args.selected_projection:
                parser.error('--selected-projection applies only to prepare; train uses the frozen plan')
            train(args.run_dir.resolve())
        else:
            parser.error('train requires a prepared run directory')
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
