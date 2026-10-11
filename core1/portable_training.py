"""Portable complete-trajectory training commissioning; no capability claims."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from .runtime import ROOT, save, sha256, timestamp, environment
from .seed_data import REVIEW_PATH, approved_rows, content_hash, load_candidates, training_sample, validate_candidates
from .supervision import render_example
from .trajectory import update_order
from .torch_training import supervised_loss, add_adapter, save_adapter


def plan_digest(metadata):
    fields = ('config','parameters','input_hashes','candidate_hashes','planned_ids','checkpoint')
    return hashlib.sha256(json.dumps({k:metadata[k] for k in fields},sort_keys=True).encode()).hexdigest()


def prepare():
    from .portable import settings, doctor, verified_model
    os.environ.update(environment(offline=True))
    from transformers import AutoTokenizer
    cfg=settings()
    if cfg['device'] != 'cpu': raise ValueError('Training resume currently verifies CPU RNG only; other devices require a separate implementation')
    path=verified_model(cfg)
    rows=load_candidates(); validate_candidates(rows)
    approved=approved_rows(rows,json.loads(REVIEW_PATH.read_text()))
    if len(approved)!=30: raise ValueError('Thirty matching human-approved seeds required')
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    samples={}
    for row in approved:
        sample=render_example(tokenizer,training_sample(row)['messages'],row['id'])
        if len(sample['tokens'])>384: raise ValueError('Complete transcript exceeds declared 384-token cap')
        if sum(t['kind']=='tool_call' for t in sample['supervised_turns'])!=len(row.get('target_actions',[])):
            raise ValueError('Tool-call supervision coverage mismatch')
        samples[row['id']]=sample
    order=update_order(approved,{key:len(s['tokens']) for key,s in samples.items()})
    run_dir=ROOT/'runs'/(timestamp().replace(':','-')+'-portable-training')
    run_dir.mkdir(parents=True)
    save(run_dir/'examples.json',[samples[k] for k in order])
    from .portable import doctor
    paths=list((ROOT/'core1').glob('*.py'))+[ROOT/'configs/portable-cpu.json',ROOT/'configs/experiment-009.md',
          ROOT/'requirements.portable.lock.txt',ROOT/'artifacts/portable-manifest.json',REVIEW_PATH,ROOT/'data/seed/candidates.jsonl',run_dir/'examples.json']
    metadata={'status':'prepared','created_at':timestamp(),'config':cfg,'hardware':doctor(),
        'parameters':{'rank':2,'alpha':4,'learning_rate':1e-5,'updates_per_phase':2,'max_seq_length':384,'dropout':0.,'optimizer':'Adam'},
        'planned_ids':order[:4],'candidate_hashes':{r['id']:content_hash(r) for r in approved},
        'checkpoint':str(run_dir/'initial-checkpoint'), 'input_hashes':{str(p.relative_to(ROOT)):sha256(p) for p in paths}}
    metadata['binding']=plan_digest(metadata)
    from .portable import archive_inputs
    archive_inputs(run_dir,metadata)
    save(run_dir/'metadata.json',metadata)
    print(run_dir)
    return run_dir


def verify_plan(run_dir,metadata):
    from .portable import verify_inputs
    if metadata['binding']!=plan_digest(metadata):raise ValueError('Training plan binding changed')
    if Path(metadata['checkpoint'])!=run_dir/'initial-checkpoint':raise ValueError('Checkpoint is outside this run')
    verify_inputs(metadata)
    rows=load_candidates();validate_candidates(rows)
    approved=approved_rows(rows,json.loads(REVIEW_PATH.read_text()))
    if {r['id']:content_hash(r) for r in approved}!=metadata['candidate_hashes']:
        raise ValueError('Training approval changed')


def worker(run_dir,phase):
    import torch
    from transformers import Qwen3_5ForCausalLM
    from peft import PeftModel
    from .portable import verified_model
    metadata=json.loads((run_dir/'metadata.json').read_text());verify_plan(run_dir,metadata)
    cfg=metadata['config'];params=metadata['parameters'];torch.set_num_threads(cfg['threads']);torch.manual_seed(cfg['seed'])
    base,loading=Qwen3_5ForCausalLM.from_pretrained(verified_model(cfg),dtype=getattr(torch,cfg['dtype']),local_files_only=True,
        trust_remote_code=False,attn_implementation='eager',output_loading_info=True)
    if loading.get('missing_keys') or loading.get('mismatched_keys') or loading.get('error_msgs'):
        raise ValueError('Incomplete text checkpoint')
    base.to(cfg['device'])
    checkpoint=run_dir/'initial-checkpoint'
    if phase=='initial':
        # Last attention value projection only, never all layers or full weights.
        target=f'model.layers.{base.config.num_hidden_layers-1}.self_attn.v_proj'
        model=add_adapter(base,[target],params['rank'],params['alpha'])
    else:
        initial=json.loads((run_dir/'initial/result.json').read_text())
        if sha256(checkpoint/'state.json')!=initial['state_sha256']:raise ValueError('Checkpoint state manifest changed')
        state=json.loads((checkpoint/'state.json').read_text())
        if state['binding']!=metadata['binding']:raise ValueError('Checkpoint plan mismatch')
        for name,digest in state['hashes'].items():
            if sha256(checkpoint/name)!=digest:raise ValueError('Checkpoint artifact changed')
        model=PeftModel.from_pretrained(base,checkpoint,is_trainable=True,local_files_only=True)
    trainable=[p for n,p in model.named_parameters() if p.requires_grad]
    if any('lora_' not in n for n,p in model.named_parameters() if p.requires_grad):raise ValueError('Unexpected full-model training')
    optimizer=torch.optim.Adam(trainable,lr=params['learning_rate'])
    if phase=='resume':
        # Only local hash-verified tensor state; weights_only forbids arbitrary pickle execution.
        loaded=torch.load(checkpoint/'optimizer.pt',map_location=cfg['device'],weights_only=True)
        optimizer.load_state_dict(loaded)
        torch.set_rng_state(torch.load(checkpoint/'rng.pt',weights_only=True))
        cursor=state['cursor']
    else: cursor=0
    samples=json.loads((run_dir/'examples.json').read_text())
    model.train()
    if phase=='resume':
        with torch.no_grad(): restored_loss=float(supervised_loss(model,samples[cursor]))
        if abs(restored_loss-state['next_loss'])>1e-5:raise ValueError('Restored next-example loss mismatch')
    history=[]
    for sample in samples[cursor:cursor+params['updates_per_phase']]:
        optimizer.zero_grad(set_to_none=True)
        loss=supervised_loss(model,sample)
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        loss.backward()
        grads=[p.grad for p in trainable if p.grad is not None]
        if not grads or not all(bool(torch.isfinite(g).all()) for g in grads) or not any(bool(g.ne(0).any()) for g in grads):
            raise ValueError('Missing, zero or nonfinite adapter gradients')
        optimizer.step();cursor+=1
        history.append({'id':sample['id'],'loss':float(loss.detach()),'tokens':len(sample['tokens'])})
    with torch.no_grad():next_loss=float(supervised_loss(model,samples[cursor]))
    destination=checkpoint if phase=='initial' else run_dir/'resumed-checkpoint'
    save_adapter(model,destination)
    torch.save(optimizer.state_dict(),destination/'optimizer.pt');torch.save(torch.get_rng_state(),destination/'rng.pt')
    names=['adapter_model.safetensors','adapter_config.json','optimizer.pt','rng.pt']
    save(destination/'state.json',{'binding':metadata['binding'],'cursor':cursor,'next_loss':next_loss,'hashes':{n:sha256(destination/n) for n in names}})
    save(run_dir/phase/'result.json',{'history':history,'cursor':cursor,'adapter_sha256':sha256(destination/'adapter_model.safetensors'),
         'state_sha256':sha256(destination/'state.json'),'restored_next_loss_verified':phase=='resume','capability_evaluation':'not performed'})


def train(run_dir):
    from .portable import monitor,doctor
    metadata=json.loads((run_dir/'metadata.json').read_text())
    if metadata['status']!='prepared':raise ValueError('Only an untouched prepared training plan can launch')
    verify_plan(run_dir,metadata)
    if any((run_dir/n).exists() for n in ('initial-checkpoint','resumed-checkpoint','initial','resume')):
        raise ValueError('Refusing to overwrite a training attempt')
    metadata['status']='running';save(run_dir/'metadata.json',metadata)
    baseline_swap=doctor()['swap_used_mib']
    results=[]
    try:
        for phase in ('initial','resume'):
            verify_plan(run_dir,metadata)
            child=run_dir/phase;child.mkdir()
            # Reuse the portable resource supervisor, keeping one swap baseline.
            command=[sys.executable,'-m','core1.portable_training','_worker',str(run_dir),'--phase',phase]
            monitor(child,metadata['config'],command=command,baseline_swap_mib=baseline_swap)
            results.append(json.loads((child/'result.json').read_text()))
        verify_plan(run_dir,metadata)
        trained=[r['id'] for result in results for r in result['history']]
        if trained!=metadata['planned_ids']:raise ValueError('Actual updates differ from frozen order')
        if results[0]['adapter_sha256']==results[1]['adapter_sha256']:raise ValueError('Resume did not update adapter')
        save(run_dir/'summary.json',{'status':'complete','phases':results,'trained_ids':trained,'scope':'Training mechanics only; no capability claim'})
        metadata['status']='complete'
    except BaseException as error:
        metadata.update(status='failed',failure=str(error));raise
    finally:
        metadata['finished_at']=timestamp();save(run_dir/'metadata.json',metadata)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','train','_worker']);parser.add_argument('run',nargs='?',type=Path)
    parser.add_argument('--phase',choices=['initial','resume'])
    args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='train':train(args.run.resolve())
    else:worker(args.run.resolve(),args.phase)


if __name__=='__main__':main()
