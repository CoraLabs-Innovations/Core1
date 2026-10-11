"""Preregistered experiment 010, untouched model and development cases only."""
import json
from .data import probes
from .portable import settings,doctor,verified_model,archive_inputs,monitor,verify_inputs
from .runtime import ROOT,save,sha256,timestamp
from .responses import grade_generation


def run():
    cfg=settings();verified_model(cfg);hardware=doctor()
    cases=probes()
    assert all(c['split']=='development' for c in cases)
    directory=ROOT/'runs'/(timestamp().replace(':','-')+'-decoding-010')
    directory.mkdir(parents=True)
    paths=list((ROOT/'core1').glob('*.py'))+[ROOT/'configs/portable-cpu.json',ROOT/'configs/experiment-010.md',ROOT/'requirements.portable.lock.txt',ROOT/'artifacts/portable-manifest.json']
    arms=[('greedy-17',False,17),('sampled-17',True,17),('sampled-23',True,23),('sampled-47',True,47)]
    metadata={'created_at':timestamp(),'status':'prepared','config':cfg,'hardware':hardware,'cases':cases,'arms':arms,
        'input_hashes':{str(p.relative_to(ROOT)):sha256(p) for p in paths},'scope':'Development decoding control, no weight changes or retention tuning'}
    archive_inputs(directory,metadata);save(directory/'metadata.json',metadata)
    print(directory,flush=True)
    results={}
    try:
        metadata['status']='running'
        for name,sampling,seed in arms:
            verify_inputs(metadata)
            child=directory/name;child.mkdir()
            child_meta={**metadata,'config':{**cfg,'sampling':sampling,'seed':seed},'response_format':'answer_only'}
            save(child/'metadata.json',child_meta)
            monitor(child,cfg,baseline_swap_mib=hardware['swap_used_mib'])
            verify_inputs(metadata)
            rows=[json.loads(line) for line in (child/'responses.jsonl').read_text().splitlines()]
            if [r['id'] for r in rows]!=[c['id'] for c in cases]:raise ValueError('Incomplete development arm')
            for row,case in zip(rows,cases):
                if row['grade']!=grade_generation(row['response'],case,row['finish_reason'],'answer_only'):
                    raise ValueError('Parent/worker grading disagreement')
            child_meta['status']='complete';save(child/'metadata.json',child_meta)
            results[name]={'correct':sum(r['grade']['correct'] for r in rows),'total':len(rows),
                'truncated':sum(r['finish_reason']=='length' for r in rows),'rows':rows,
                'families':{family:sum(r['grade']['correct'] for r in rows if r['family']==family) for family in sorted({c['family'] for c in cases})}}
            print(name,results[name]['correct'],'/',len(rows),flush=True)
        metadata['status']='complete'
    except BaseException as error:
        metadata.update(status='failed',failure=str(error));raise
    finally:
        metadata['finished_at']=timestamp();save(directory/'metadata.json',metadata)
        save(directory/'summary.json',{'metadata':metadata,'arms':results,'scope':metadata['scope']})


if __name__=='__main__':run()
