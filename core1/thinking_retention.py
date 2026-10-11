"""One fixed, preregistered thinking retention-readiness control (012)."""
import json
import os
from .runtime import ROOT, save, sha256, timestamp, environment
from .portable import settings, doctor, verified_model, archive_inputs, verify_inputs, monitor, selected_cases
from .thinking import score_tokens
from .readiness import retention_readiness


def run():
    os.environ.update(environment(offline=True))
    from transformers import AutoTokenizer
    cfg = {**settings(), 'enable_thinking': True, 'max_tokens': 768, 'thinking_diagnostic': True}
    path = verified_model(cfg)
    hardware = doctor()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    cases = selected_cases('retention')
    if len(cases) != 12 or len({case['id'] for case in cases}) != 12 or any(case['split'] != 'retention' for case in cases):
        raise ValueError('Protocol requires the unchanged twelve-case retention control')
    directory = ROOT / 'runs' / (timestamp().replace(':', '-') + '-thinking-retention-012')
    directory.mkdir(parents=True, exist_ok=False)
    paths = list((ROOT / 'core1').glob('*.py')) + [ROOT / name for name in (
        'configs/portable-cpu.json', 'configs/experiment-012.md', 'data/evaluation/pilot.jsonl',
        'requirements.portable.lock.txt', 'artifacts/portable-manifest.json')]
    metadata = {'status': 'prepared', 'created_at': timestamp(), 'config': cfg, 'hardware': hardware,
                'cases': cases, 'response_format': 'answer_only',
                'input_hashes': {str(p.relative_to(ROOT)): sha256(p) for p in paths},
                'scope': 'Fixed retention readiness only; no training or broad preservation claim'}
    archive_inputs(directory, metadata)
    save(directory / 'metadata.json', metadata)
    print(directory, flush=True)
    rows = []
    try:
        metadata['status'] = 'running'
        save(directory / 'metadata.json', metadata)
        for index, case in enumerate(cases):
            verify_inputs(metadata)
            child = directory / f'case-{index + 1:02d}'
            child.mkdir()
            child_meta = {**metadata, 'cases': [case]}
            save(child / 'metadata.json', child_meta)
            monitor(child, cfg, baseline_swap_mib=hardware['swap_used_mib'])
            verify_inputs(metadata)
            current = [json.loads(line) for line in (child / 'responses.jsonl').read_text().splitlines()]
            if len(current) != 1 or current[0]['id'] != case['id']:
                raise ValueError('Missing or mismatched retention response')
            row = current[0]
            answer, grade, channel = score_tokens(row['token_ids'], tokenizer, case, row['finish_reason'], True)
            if (answer, grade, channel) != (row['response'], row['grade'], row['channel']):
                raise ValueError('Parent/worker retention scoring mismatch')
            if len(row['token_ids']) > cfg['max_tokens']:
                raise ValueError('Retention response exceeded fixed token cap')
            rows.append(row)
            child_meta['status'] = 'complete'
            save(child / 'metadata.json', child_meta)
            print(case['id'], row['grade']['correct'], len(rows), '/ 12', flush=True)
        metadata['status'] = 'complete'
    except BaseException as error:
        metadata.update(status='failed', failure=str(error))
        raise
    finally:
        metadata['finished_at'] = timestamp()
        save(directory / 'metadata.json', metadata)
        summary = {'metadata': metadata, 'readiness': retention_readiness(rows, cases), 'rows': rows}
        save(directory / 'summary.json', summary)
        print(json.dumps(summary['readiness']), flush=True)


if __name__ == '__main__':
    run()
