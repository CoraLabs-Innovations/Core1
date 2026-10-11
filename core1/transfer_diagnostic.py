"""Experiment014 fixed two-arm fresh synthetic validation pilot."""
import json
import os
from .runtime import ROOT, save, sha256, timestamp, environment
from .portable import settings, doctor, verified_model, archive_inputs, verify_inputs, monitor
from .thinking import score_tokens
from .validation014 import cases


def run():
    os.environ.update(environment(offline=True))
    from transformers import AutoTokenizer
    cfg={**settings(),'enable_thinking':True,'max_tokens':768,'thinking_diagnostic':True}
    records=cases()
    hardware=doctor();path=verified_model(cfg)
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    directory=ROOT/'runs'/(timestamp().replace(':','-')+'-transfer-014')
    directory.mkdir(parents=True,exist_ok=False)
    (directory/'cases.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in records))
    paths=list((ROOT/'core1').glob('*.py'))+list((ROOT/'tests').glob('*.py'))+[ROOT/name for name in (
        'configs/portable-cpu.json','configs/experiment-014.md','requirements.portable.lock.txt',
        'artifacts/portable-manifest.json')]+[directory/'cases.jsonl']
    metadata={'status':'prepared','created_at':timestamp(),'config':cfg,'hardware':hardware,'cases':records,
        'response_format':'answer_only','input_hashes':{str(p.relative_to(ROOT)):sha256(p) for p in paths},
        'scope':'Fresh synthetic near-transfer validation; no independent human review, training or final-test claim'}
    archive_inputs(directory,metadata);save(directory/'metadata.json',metadata)
    print(directory,flush=True);arms={'baseline':[],'controller':[]}
    try:
        metadata['status']='running';save(directory/'metadata.json',metadata)
        for index,case in enumerate(records):
            order=['baseline','controller'] if index%2==0 else ['controller','baseline']
            for arm in order:
                verify_inputs(metadata)
                arm_cfg={**cfg,**({'answer_reserve':64} if arm=='controller' else {})}
                child=directory/f'case-{index+1:02d}-{arm}';child.mkdir()
                child_meta={**metadata,'config':arm_cfg,'cases':[case]};save(child/'metadata.json',child_meta)
                monitor(child,arm_cfg,baseline_swap_mib=hardware['swap_used_mib']);verify_inputs(metadata)
                current=[json.loads(line) for line in (child/'responses.jsonl').read_text().splitlines()]
                if len(current)!=1 or current[0]['id']!=case['id']:raise ValueError('Missing or mismatched response')
                row=current[0]
                answer,grade,channel=score_tokens(row['token_ids'],tokenizer,case,row['finish_reason'],True)
                if (answer,grade,channel)!=(row['response'],row['grade'],row['channel']):raise ValueError('Parent scoring disagrees')
                if len(row['token_ids'])>768:raise ValueError('Response exceeds frozen cap')
                if arm=='controller':
                    b=row['budget_control']
                    if b['injected_tokens']!=int(b['forced_boundary']) or b['model_generated_tokens']+b['injected_tokens']!=len(row['token_ids']):raise ValueError('Invalid controller ledger')
                arms[arm].append(row);child_meta['status']='complete';save(child/'metadata.json',child_meta)
                print(index+1,arm,case['id'],row['grade']['correct'],'complete',row['grade']['generation_complete'],flush=True)
        metadata['status']='complete'
    except BaseException as error:
        metadata.update(status='failed',failure=str(error));raise
    finally:
        metadata['finished_at']=timestamp();save(directory/'metadata.json',metadata)
        summary={'metadata':metadata,'arms':{name:{'rows':rows,'correct':sum(r['grade']['correct'] for r in rows),'total':len(rows)} for name,rows in arms.items()}}
        save(directory/'summary.json',summary);print('status',metadata['status'],flush=True)

if __name__=='__main__':run()
