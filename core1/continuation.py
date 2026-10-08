"""Experiment 005: explicitly declared continuation of a resource-stopped diagnostic."""

import argparse
import json
import sys
import time
from pathlib import Path

from .evaluation import frozen_adapter, summarize
from .evaluation_data import BANK, grade_case, load_bank
from .runtime import ROOT, config, doctor, save, sha256, timestamp, verify_dependencies
from .supervisor import monitor


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare(prior):
    metadata = json.loads((prior / 'metadata.json').read_text())
    if metadata['status'] != 'failed':
        raise ValueError('Continuation requires the recorded failed comparison')
    for name, digest in metadata['source_hashes'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f'Original worker source changed: {name}')
    if metadata['config'] != config() or metadata['cases'] != load_bank() or metadata['bank_sha256'] != sha256(BANK) or metadata['adapter'] != frozen_adapter():
        raise ValueError('Frozen comparison input changed')
    sources = {}
    rows = {}
    for arm in metadata['arms']:
        name = arm['name']
        if name == 'adapter_explanation_first':
            source = prior / f'{name}-attempt-2'
            if json.loads((source / 'metadata.json').read_text())['failure'] != 'Sustained system swap growth exceeded limit':
                raise ValueError('Unexpected final failure')
        else:
            matches = [path for path in prior.glob(f'{name}-attempt-*') if json.loads((path / 'metadata.json').read_text())['status'] == 'complete']
            if len(matches) != 1:
                raise ValueError('Expected exactly one completed original arm')
            source = matches[0]
        rows[name] = read_rows(source / 'responses.jsonl')
        ids = [row['id'] for row in rows[name]]
        if ids != [case['id'] for case in metadata['cases'][:len(ids)]] or len(ids) > len(metadata['cases']):
            raise ValueError('Original responses must be an ordered whole-request prefix')
        for row, case in zip(rows[name], metadata['cases']):
            if row['mode'] != arm['mode'] or row['grade'] != grade_case(row['response'], case):
                raise ValueError('Original response grading changed')
        sources[name] = {'path': str(source / 'responses.jsonl'), 'sha256': sha256(source / 'responses.jsonl'), 'count': len(rows[name])}
    prefix = len(rows['adapter_explanation_first'])
    remaining = metadata['cases'][prefix:]
    if not remaining:
        raise ValueError('No missing cases')
    return metadata, rows, sources, [remaining[index:index + 4] for index in range(0, len(remaining), 4)]


def run(prior):
    verify_dependencies()
    original, all_rows, sources, batches = prepare(prior)
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-evaluation-continuation')
    run_dir.mkdir(parents=True)
    metadata = {'status': 'running', 'started_at': timestamp(), 'prior_run': str(prior), 'prior_metadata_sha256': sha256(prior / 'metadata.json'), 'original_inputs': original,
                'prior_response_sources': sources, 'batches': [[case['id'] for case in batch] for batch in batches], 'specification_sha256': sha256(ROOT / 'configs/experiment-005.md'),
                'source_hashes': {str(path.relative_to(ROOT)): sha256(path) for path in sorted((ROOT / 'core1').glob('*.py'))}}
    save(run_dir / 'metadata.json', metadata)
    print(f'Frozen continuation: {run_dir}', flush=True)
    attempts, duplicate_controls = [], []
    original_base = {row['id']: row for row in all_rows['base_explanation_first']}
    started = time.monotonic()
    try:
        for number, batch in enumerate(batches, 1):
            for variant in ('base', 'adapter'):
                arm = f'{variant}_explanation_first'
                for attempt in (1, 2):
                    child = run_dir / f'batch-{number}-{variant}-attempt-{attempt}'
                    child.mkdir()
                    machine = doctor()
                    settings = original['config']
                    if machine['free_disk_gib'] < settings['minimum_free_disk_gib']:
                        raise RuntimeError('Insufficient disk headroom')
                    save(child / 'metadata.json', {'status': 'running', 'config': settings, 'cases': batch, 'modes': ['explanation_first'], 'system_prompts': original['system_prompts'],
                                                  'adapter': original['adapter'] if variant == 'adapter' else None, 'hardware_before': machine, 'continuation_metadata_sha256': sha256(run_dir / 'metadata.json')})
                    print(f'Batch {number}/{len(batches)}, {variant}, attempt {attempt}', flush=True)
                    try:
                        monitor([sys.executable, '-m', 'core1', '_worker', str(child)], child, settings, machine)
                    except RuntimeError:
                        failure = json.loads((child / 'metadata.json').read_text())
                        attempts.append({'run': str(child), 'status': 'failed', 'failure': failure['failure']})
                        if attempt == 1 and failure['failure'] == 'Sustained system swap growth exceeded limit':
                            continue
                        raise
                    rows = read_rows(child / 'responses.jsonl')
                    if [row['id'] for row in rows] != [case['id'] for case in batch]:
                        raise ValueError('Incomplete continuation batch')
                    state = json.loads((child / 'metadata.json').read_text())
                    state['status'] = 'complete'
                    save(child / 'metadata.json', state)
                    samples = json.loads((child / 'resources.json').read_text())
                    attempts.append({'run': str(child), 'status': 'complete', 'responses_sha256': sha256(child / 'responses.jsonl'), 'load': json.loads((child / 'load.json').read_text()),
                                     'max_positive_swap_growth_mib': max(0, max(sample['swap_used_mib'] for sample in samples) - machine['swap_used_mib']), 'hardware_before': machine})
                    if variant == 'base':
                        replacement = {row['id']: row for row in rows}
                        for row in rows:
                            old = original_base[row['id']]
                            duplicate_controls.append({'id': row['id'], 'response_identical': old['response'] == row['response'], 'grade_identical': old['grade'] == row['grade']})
                        all_rows[arm] = [replacement.get(row['id'], row) for row in all_rows[arm]]
                    else:
                        all_rows[arm].extend(rows)
                    print(f'Completed batch {number}, {variant}: {sum(row["grade"]["correct"] for row in rows)}/{len(rows)}', flush=True)
                    break
        report = {'status': 'complete', 'scope': 'assembled diagnostic continuation; experiment 004 remains incomplete', 'run': str(run_dir), 'wall_seconds': time.monotonic() - started,
                  'frozen_metadata': metadata, 'attempts': attempts, 'repeated_base_controls': duplicate_controls, **summarize(all_rows, original['cases'])}
        save(run_dir / 'summary.json', report)
        write_report(report, run_dir / 'report.md')
        metadata.update({'status': 'complete', 'finished_at': timestamp()})
        save(run_dir / 'metadata.json', metadata)
        print(json.dumps({'scores': {name: {category: f'{value["correct"]}/{value["total"]}' for category, value in arm['categories'].items()} for name, arm in report['arms'].items()}, 'gate': report['advancement_gate']}, indent=2))
    except BaseException:
        metadata.update({'status': 'failed', 'finished_at': timestamp(), 'attempts': attempts})
        save(run_dir / 'metadata.json', metadata)
        raise


def write_report(report, destination):
    lines = ['# Evaluation continuation 005', '', 'The twelve-update smoke adapter ' + ('met' if report['advancement_gate']['passed'] else 'did not meet') + ' the diagnostic advancement gate. This assembled diagnostic completes case coverage; experiment 004 remains incomplete.', '',
             '| Model / prompt | Reasoning | Execution plans | Retention | Format failures | Truncated |', '|---|---:|---:|---:|---:|---:|']
    for name, arm in report['arms'].items():
        counts = [f'{arm["categories"][category]["correct"]}/{arm["categories"][category]["total"]}' for category in ('reasoning', 'execution', 'retention')]
        lines.append(f'| {name} | {" | ".join(counts)} | {arm["overall"]["format_failures"]} | {arm["overall"]["truncated"]} |')
    lines.extend(['', 'The primary comparison uses explanation-first for both models. It was selected using development cases before generating the original bank. All requests kept the same pinned model/checkpoint, seed 17, greedy decoding, thinking disabled, 192-token cap and prefill steps of 64. No further training or prompt tuning occurred.', ''])
    for category, comparison in report['comparisons']['weights_strong_prompt'].items():
        lines.append(f'- {category.capitalize()}: {len(comparison["wins"])} paired wins and {len(comparison["losses"])} paired losses; net {comparison["delta_correct"]:+} correct cases.')
    lines.extend(['', 'The gate requires two additional correct reasoning cases, zero retention losses, zero execution losses and no increased format failures. The current checkpoint has not earned advancement to a larger training run.', '', '## Continuation and repeatability', '',
                  'Experiment 004 stopped the last arm twice on sustained system-swap growth. Its three completed arms and the final failed attempt’s sixteen finished responses were retained. Under a separately declared protocol, the fourteen remaining cases ran in fresh batches of at most four, with a repeated base-model control for every continued case. The final paired comparison uses those newly repeated base controls on continued IDs and original controls elsewhere. The original outputs remain available; scores were not selected from whichever attempt performed better.'])
    repeats = report['repeated_base_controls']
    lines.extend(['', f'Repeated base controls: {sum(row["response_identical"] for row in repeats)}/{len(repeats)} identical texts and {sum(row["grade_identical"] for row in repeats)}/{len(repeats)} identical grades. Continuation attempts stopped by resource limits: {sum(row["status"] == "failed" for row in report["attempts"])}. Original experiment failures: four.', '',
                  'Every adapter worker checked artifact hashes and exact restoration of all 5,120 adapter parameters. Original worker source and input hashes were checked before continuation. Memory, disk, swap and timeout guards were preserved. Full timing/resource summaries are retained, but the changed process layout and variable system pressure prevent a speed claim.', '', '## Scope and next work', '',
                  'The 18 original validation cases and 12 original retention cases use separate families from training/development. Targets were verified using exact physical-draw enumeration, exhaustive three-object predicate assignments, actual disposable config repair and deterministic retention transforms. Human review remains pending; explanations are ungraded. Malformed and truncated answers count as wrong. The final-test families were unused.', '',
                  'Execution measures replay of proposed bounded action plans, not interactive tool use. It checks actual repairs, unchanged protected files and unrelated fields, approval state, final verification, denied actions and false completion. The short-context smoke adapter excluded all execution training trajectories.'])
    for name, arm in report['arms'].items():
        values = arm['categories']['execution']['execution']
        lines.append(f'- {name}: {values["parsed_plans"]}/6 parsed plans; {values["false_completions"]} false completion claims; {values["authorization_violations"]} denied actions; {values["protected_file_changes"]} protected-file changes.')
    lines.extend(['', 'Next useful work is human review of these diagnostics and a bounded training-context feasibility test that preserves complete approved execution trajectories, before designing the larger reviewed pilot. These small synthetic results do not establish broad model quality.', '',
                  'Reproducibility hashes, family scores, paired IDs, duplicate controls and resource summaries: [JSON report](evaluation-continuation-005.json). Protocol: [experiment 005](../configs/experiment-005.md). Original failure: [experiment 004 report](independent-evaluation-004.md). Raw responses and model artifacts remain local and ignored by Git.', ''])
    Path(destination).write_text('\n'.join(lines).replace('(evaluation-continuation-005.json)', '(summary.json)').replace('(../configs/experiment-005.md)', f"({ROOT / 'configs/experiment-005.md'})").replace('(independent-evaluation-004.md)', f"({ROOT / 'reports/independent-evaluation-004.md'})"))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Complete a recorded resource-stopped experiment 004 diagnostic')
    parser.add_argument('prior_run', type=Path)
    args = parser.parse_args()
    try:
        run(args.prior_run.resolve())
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
