"""Explicit continuation without rerunning completed outcomes."""
import sys,json,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core1.runtime import ROOT,save,sha256,timestamp,environment
from core1.portable import doctor,verified_model,verify_inputs,archive_inputs,monitor
from core1.thinking import score_tokens

def run():
 old=ROOT/'runs/2026-10-11T22-05-22.043345+00-00-transfer-014'
 meta=json.loads((old/'metadata.json').read_text());verify_inputs(meta)
 if meta['status']!='interrupted':raise ValueError('Original run must be explicitly closed as interrupted')
 os.environ.update(environment(offline=True))
 from transformers import AutoTokenizer
 cfg=meta['config'];hardware=doctor();path=verified_model(cfg)
 tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
 new=ROOT/'runs'/(timestamp().replace(':','-')+'-transfer-014-recovery');new.mkdir()
 hashes={**meta['input_hashes'],**{str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__).resolve(),ROOT/'configs/experiment-014-recovery.md',old/'metadata.json',old/'summary.json']}}
 m={**meta,'status':'prepared','created_at':timestamp(),'hardware':hardware,'original_run':str(old.relative_to(ROOT)),'input_hashes':hashes}
 m.pop('failure',None);m.pop('finished_at',None)
 arms={'baseline':[],'controller':[]};locations={}
 # Validate and freeze completed observations before any new generation.
 for index,case in enumerate(meta['cases']):
  for arm in ('baseline','controller'):
   c=old/f'case-{index+1:02d}-{arm}';f=c/'responses.jsonl'
   if f.exists() and f.read_text().strip():
    cm=json.loads((c/'metadata.json').read_text())
    if cm['status']!='complete':raise ValueError('Ambiguous partial result requires manual review')
    rows=[json.loads(x) for x in f.read_text().splitlines()]
    if len(rows)!=1 or rows[0]['id']!=case['id']:raise ValueError('Malformed completed slot')
    for q in (f,c/'metadata.json',c/'resources.json'):hashes[str(q.relative_to(ROOT))]=sha256(q)
    locations[(index,arm)]=c
 archive_inputs(new,m);save(new/'metadata.json',m);print(new,flush=True)
 try:
  m['status']='running';save(new/'metadata.json',m)
  for index,case in enumerate(meta['cases']):
   for arm in (['baseline','controller'] if index%2==0 else ['controller','baseline']):
    verify_inputs(m);ac={**cfg,**({'answer_reserve':64} if arm=='controller' else {})}
    resumed=(index,arm) not in locations
    c=locations.get((index,arm),new/f'case-{index+1:02d}-{arm}')
    if resumed:
     c.mkdir();cm={**m,'config':ac,'cases':[case]};save(c/'metadata.json',cm)
     monitor(c,ac,baseline_swap_mib=hardware['swap_used_mib']);verify_inputs(m)
    rows=[json.loads(x) for x in (c/'responses.jsonl').read_text().splitlines()]
    if len(rows)!=1 or rows[0]['id']!=case['id']:raise ValueError('Invalid slot')
    row=rows[0];answer,grade,channel=score_tokens(row['token_ids'],tokenizer,case,row['finish_reason'],True)
    if (answer,grade,channel)!=(row['response'],row['grade'],row['channel']):raise ValueError('Scoring mismatch')
    if len(row['token_ids'])>768:raise ValueError('Token cap exceeded')
    if arm=='controller':
     b=row['budget_control']
     if b['injected_tokens']!=int(b['forced_boundary']) or b['model_generated_tokens']+b['injected_tokens']!=len(row['token_ids']):raise ValueError('Token ledger mismatch')
    row={**row,'source_directory':str(c.relative_to(ROOT)),'resumed':resumed};arms[arm].append(row)
    if resumed:cm['status']='complete';save(c/'metadata.json',cm)
    print(index+1,arm,row['grade']['correct'],'resumed',resumed,flush=True)
  m['status']='complete'
 except BaseException as e:m.update(status='failed',failure=str(e));raise
 finally:
  m['finished_at']=timestamp();save(new/'metadata.json',m)
  save(new/'summary.json',{'metadata':m,'arms':{k:{'rows':v,'correct':sum(r['grade']['correct'] for r in v),'total':len(v)} for k,v in arms.items()}})
  print('status',m['status'],flush=True)
if __name__=='__main__':run()
