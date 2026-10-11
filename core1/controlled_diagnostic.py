"""Experiment013: declared reserved-answer intervention on development only."""
import json
import os
from .runtime import ROOT, save, sha256, timestamp, environment
from .portable import settings, doctor, verified_model, archive_inputs, verify_inputs, monitor
from .data import probes
from .thinking import score_tokens

CONTROL = ROOT / 'runs/2026-10-11T20-05-12.725646+00-00-thinking-011/summary.json'


def run():
    os.environ.update(environment(offline=True))
    from transformers import AutoTokenizer
    cfg = {**settings(), 'enable_thinking': True, 'max_tokens': 768,
           'thinking_diagnostic': True, 'answer_reserve': 64}
    cases = probes()
    historical = json.loads(CONTROL.read_text())
    old_cfg = historical['metadata']['config']
    if historical['metadata']['status'] != 'complete' or historical['metadata']['cases'] != cases:
        raise ValueError('Historical development control is incomplete or has different cases')
    for key in ('model_id','revision','device','dtype','threads','seed'):
        if cfg[key] != old_cfg[key]:raise ValueError('Historical control setting differs: '+key)
    control_rows = historical['arms']['thinking-768']['rows']
    if [r['id'] for r in control_rows] != [c['id'] for c in cases]:raise ValueError('Historical case order mismatch')
    hardware=doctor();path=verified_model(cfg)
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    directory=ROOT/'runs'/(timestamp().replace(':','-')+'-controlled-013');directory.mkdir(parents=True,exist_ok=False)
    paths=list((ROOT/'core1').glob('*.py'))+[ROOT/name for name in (
        'configs/portable-cpu.json','configs/experiment-013.md','requirements.portable.lock.txt',
        'artifacts/portable-manifest.json')]+[CONTROL]
    metadata={'status':'prepared','created_at':timestamp(),'config':cfg,'hardware':hardware,'cases':cases,
        'response_format':'answer_only','historical_control':str(CONTROL.relative_to(ROOT)),
        'input_hashes':{str(p.relative_to(ROOT)):sha256(p) for p in paths},
        'scope':'Development inference-policy test against historical control; no learned gain or final benchmark claim'}
    archive_inputs(directory,metadata);save(directory/'metadata.json',metadata)
    print(directory,flush=True);rows=[]
    try:
        metadata['status']='running';save(directory/'metadata.json',metadata)
        for index,case in enumerate(cases):
            verify_inputs(metadata);child=directory/f'case-{index+1:02d}';child.mkdir()
            child_meta={**metadata,'cases':[case]};save(child/'metadata.json',child_meta)
            monitor(child,cfg,baseline_swap_mib=hardware['swap_used_mib']);verify_inputs(metadata)
            current=[json.loads(line) for line in (child/'responses.jsonl').read_text().splitlines()]
            if len(current)!=1 or current[0]['id']!=case['id']:raise ValueError('Missing or mismatched response')
            row=current[0];answer,grade,channel=score_tokens(row['token_ids'],tokenizer,case,row['finish_reason'],True)
            if (answer,grade,channel)!=(row['response'],row['grade'],row['channel']):raise ValueError('Parent scoring disagrees')
            b=row['budget_control']
            if len(row['token_ids'])>768 or b['injected_tokens']!=int(b['forced_boundary']):raise ValueError('Invalid intervention accounting')
            if b['model_generated_tokens']+b['injected_tokens']!=len(row['token_ids']):raise ValueError('Token ledger mismatch')
            rows.append(row);child_meta['status']='complete';save(child/'metadata.json',child_meta)
            print(case['id'],row['grade']['correct'],'forced',b['forced_boundary'],len(rows),'/12',flush=True)
        metadata['status']='complete'
    except BaseException as error:
        metadata.update(status='failed',failure=str(error));raise
    finally:
        metadata['finished_at']=timestamp();save(directory/'metadata.json',metadata)
        summary={'metadata':metadata,'rows':rows,'correct':sum(r['grade']['correct'] for r in rows),'total':len(rows),
            'historical_correct':historical['arms']['thinking-768']['correct'],
            'wins':[r['id'] for old,r in zip(control_rows,rows) if r['grade']['correct'] and not old['grade']['correct']],
            'losses':[r['id'] for old,r in zip(control_rows,rows) if old['grade']['correct'] and not r['grade']['correct']]}
        save(directory/'summary.json',summary);print('status',metadata['status'],'correct',summary['correct'],flush=True)


if __name__=='__main__':run()
