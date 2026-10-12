"""Frozen latency-first observed-validation comparison, experiment015."""
import json,os,time
from .runtime import ROOT,save,sha256,timestamp,environment
from .portable import settings,doctor,verified_model,archive_inputs,verify_inputs,monitor
from .thinking import score_tokens
from .validation014 import cases

def run():
 os.environ.update(environment(offline=True))
 from transformers import AutoTokenizer
 cfg=settings();hardware=doctor();path=verified_model(cfg)
 tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
 records=cases();arms=[('direct-greedy-17',False,False,17,32)]+[(f'direct-sampled-{seed}',False,True,seed,32) for seed in (17,23,47)]+[(f'thinking-sampled-{seed}',True,True,seed,192) for seed in (17,23,47)]
 directory=ROOT/'runs'/(timestamp().replace(':','-')+'-speed-015');directory.mkdir()
 save(directory/'cases.json',records)
 paths=list((ROOT/'core1').glob('*.py'))+list((ROOT/'tests').glob('*.py'))+[ROOT/n for n in ('configs/portable-cpu.json','configs/experiment-015.md','requirements.portable.lock.txt','artifacts/portable-manifest.json','artifacts/portable-model/README.md')]+[directory/'cases.json']
 meta={'status':'prepared','created_at':timestamp(),'hardware':hardware,'config':cfg,'cases':records,'arms':arms,'response_format':'answer_only','input_hashes':{str(p.relative_to(ROOT)):sha256(p) for p in paths},'scope':'Observed synthetic validation protocol development, speed and accuracy; no training or fresh generalization claim'}
 archive_inputs(directory,meta);save(directory/'metadata.json',meta);print(directory,flush=True);results={}
 try:
  meta['status']='running';save(directory/'metadata.json',meta)
  for name,thinking,sampling,seed,cap in arms:
   ac={**cfg,'enable_thinking':thinking,'sampling':sampling,'seed':seed,'max_tokens':cap,'thinking_diagnostic':True,'sampling_profile':'thinking_text' if thinking else 'nonthinking_text'}
   results[name]={'rows':[],'workers':[]}
   for chunk in range(3):
    verify_inputs(meta);subset=records[chunk*4:(chunk+1)*4];child=directory/f'{name}-batch{chunk+1}';child.mkdir()
    cm={**meta,'config':ac,'cases':subset};save(child/'metadata.json',cm)
    start=time.monotonic();monitor(child,ac,baseline_swap_mib=hardware['swap_used_mib']);elapsed=time.monotonic()-start;verify_inputs(meta)
    rows=[json.loads(x) for x in (child/'responses.jsonl').read_text().splitlines()]
    if [r['id'] for r in rows]!=[c['id'] for c in subset]:raise ValueError('Missing or mismatched output')
    for row,case in zip(rows,subset):
     a,g,c=score_tokens(row['token_ids'],tokenizer,case,row['finish_reason'],thinking)
     if (a,g,c)!=(row['response'],row['grade'],row['channel']):raise ValueError('Parent scoring mismatch')
     if len(row['token_ids'])>cap:raise ValueError('Token cap exceeded')
    results[name]['rows'].extend(rows);results[name]['workers'].append({'directory':str(child.relative_to(ROOT)),'elapsed_seconds':elapsed,'load':json.loads((child/'load.json').read_text())})
    cm['status']='complete';save(child/'metadata.json',cm)
    print(name,chunk+1,sum(r['grade']['correct'] for r in results[name]['rows']),len(results[name]['rows']),flush=True)
   save(directory/'progress.json',results)
  meta['status']='complete'
 except BaseException as e:meta.update(status='failed',failure=str(e));raise
 finally:
  meta['finished_at']=timestamp();save(directory/'metadata.json',meta);save(directory/'summary.json',{'metadata':meta,'arms':results});print('status',meta['status'],flush=True)
if __name__=='__main__':run()
