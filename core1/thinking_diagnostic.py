"""Experiment 011: a frozen 2x2 thinking/budget development diagnostic."""
import json
import os
from .runtime import ROOT,save,sha256,timestamp,environment
from .portable import settings,doctor,verified_model,archive_inputs,verify_inputs,monitor
from .data import probes
from .thinking import score_tokens


def run():
    os.environ.update(environment(offline=True))
    from transformers import AutoTokenizer
    cfg=settings();model_path=verified_model(cfg);hardware=doctor()
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
    cases=probes()
    arms=[('plain-192',False,192),('thinking-192',True,192),('plain-768',False,768),('thinking-768',True,768)]
    directory=ROOT/'runs'/(timestamp().replace(':','-')+'-thinking-011');directory.mkdir(parents=True)
    paths=list((ROOT/'core1').glob('*.py'))+[ROOT/'configs/portable-cpu.json',ROOT/'configs/experiment-011.md',ROOT/'requirements.portable.lock.txt',ROOT/'artifacts/portable-manifest.json']
    metadata={'status':'prepared','created_at':timestamp(),'config':cfg,'hardware':hardware,'cases':cases,'arms':arms,
        'input_hashes':{str(p.relative_to(ROOT)):sha256(p) for p in paths},'scope':'Development inference protocol only; no learned gain or retention claim'}
    archive_inputs(directory,metadata);save(directory/'metadata.json',metadata)
    print(directory,flush=True)
    results={};partial={}
    try:
        metadata['status']='running'
        for name,thinking,budget in arms:
            rows=[]
            for offset in range(0,len(cases),3):
                verify_inputs(metadata)
                batch=cases[offset:offset+3]
                child=directory/f'{name}-batch-{offset//3+1}';child.mkdir()
                child_cfg={**cfg,'enable_thinking':thinking,'max_tokens':budget,'thinking_diagnostic':True}
                child_meta={**metadata,'config':child_cfg,'cases':batch,'response_format':'answer_only'}
                save(child/'metadata.json',child_meta)
                monitor(child,child_cfg,baseline_swap_mib=hardware['swap_used_mib'])
                verify_inputs(metadata)
                current=[json.loads(line) for line in (child/'responses.jsonl').read_text().splitlines()]
                if [r['id'] for r in current]!=[c['id'] for c in batch]:raise ValueError('Incomplete diagnostic batch')
                for row,case in zip(current,batch):
                    answer,grade,channel=score_tokens(row['token_ids'],tokenizer,case,row['finish_reason'],thinking)
                    if (answer,grade,channel)!=(row['response'],row['grade'],row['channel']):raise ValueError('Parent/worker channel scoring disagreement')
                    if len(row['token_ids'])>budget:raise ValueError('Generation exceeded declared budget')
                rows.extend(current);partial[name]=rows
                child_meta['status']='complete';save(child/'metadata.json',child_meta)
                print(name,'completed',len(rows),'cases',flush=True)
            results[name]={'correct':sum(r['grade']['correct'] for r in rows),'total':len(rows),
                'truncated':sum(r['finish_reason']=='length' for r in rows),'channel_failures':sum(not r['grade']['channel_valid'] for r in rows),
                'rows':rows,'families':{f:sum(r['grade']['correct'] for r in rows if r['family']==f) for f in sorted({c['family'] for c in cases})}}
            print(name,results[name]['correct'],'/',len(rows),flush=True)
        metadata['status']='complete'
    except BaseException as error:
        metadata.update(status='failed',failure=str(error));raise
    finally:
        metadata['finished_at']=timestamp();save(directory/'metadata.json',metadata)
        save(directory/'summary.json',{'metadata':metadata,'arms':results,'partial_arms':{k:v for k,v in partial.items() if k not in results},'scope':metadata['scope']})


if __name__=='__main__':run()
