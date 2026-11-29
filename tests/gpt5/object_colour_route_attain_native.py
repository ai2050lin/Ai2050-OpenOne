"""Recapture only the declared BF16 query endpoints inside the frozen original sweep."""
from collections import Counter
from contextlib import redirect_stdout
from functools import partial
import os
import sys
import traceback
from unittest.mock import patch

import numpy as np

from object_colour_route_attain import D, PARENT, ROOT, MODEL, TRAIN, checked_dir, digest, file_sha, lines, read, save
from object_colour_route_pilot import write_lines
from object_colour_route_pilot_native import load_inputs
import object_colour_route_pilot_sweep as sweep
from object_colour_route_dose import widen
from object_colour_route_attain_proof import check_arithmetic, proof, rank, validate_cuda


def capture_site(storage, picked, counters):
    def capture(m,pack,work,q,k,v,samples,arm,post,blocked,selected_sham):
        t=m.t
        local=[]
        for lane,row in pack['slots']:
            cid=row['case_id'];key=(cid,arm)
            layer=counters[key];counters[key]+=1
            if cid in picked and arm==picked[cid]['early_arm'] and layer==picked[cid]['layer']:
                local.append((lane,row,picked[cid]))
        if not local:return
        displacement=blocked.float()-post.float()
        direction=displacement.roll(173,dims=-1).clone();direction[...,::2]*=-1
        target=displacement.norm(dim=-1)
        assert all((item['case'] not in storage) for _,_,item in local)
        scale=t.ones_like(target);best=post;err=target
        saved={row['case_id']:[] for _,row,_ in local}
        for _ in range(3):
            value=(post.float()+direction*scale[...,None]).to(post.dtype)
            delivered=(value.float()-post.float()).norm(dim=-1)
            difference=(delivered-target).abs()
            best=t.where((difference<err)[...,None],value,best)
            err=t.minimum(err,difference)
            for lane,row,item in local:
                i=work['left'][lane]+item['position'];cid=row['case_id']
                saved[cid].append((float(scale[lane,i]),float(delivered[lane,i]),sweep.bf_bits(t,value[lane,i])))
            scale*=t.where(delivered>0,target/delivered.clamp_min(1e-20),t.ones_like(target))
        assert t.equal(best,selected_sham)
        for lane,row,site in local:
            cid=row['case_id'];loc=work['left'][lane];i=loc+site['position']
            assert int(work['ids'][lane,i])==site['token_id']
            assert bool(work['focus'][lane,i]) and i<work['ids'].shape[1]-1
            at=[loc+j for j in row['span']]
            attention=m.read(q[lane:lane+1,:,i:i+1],k[lane:lane+1],work['mask'][lane:lane+1,:,i,:])
            storage[cid]=dict(endpoints=sweep.bf_bits(t,t.stack([post[lane,i],blocked[lane,i],best[lane,i]])),
                direction=sweep.fp(direction[lane,i]),tried=saved[cid],
                q=sweep.bf_bits(t,q[lane,:,i]),k=sweep.bf_bits(t,k[lane,:,at]),v=sweep.bf_bits(t,v[lane,:,at]),
                attention=sweep.fp(attention[0,:,at]),lane=lane)
    return capture


def inputs():
    frozen=read(D/'freeze.json');p=read(D/'protocol.json')
    assert digest(p)==read(D/'preflight.json')['plan_sha256'] and read(D/'registration.json')['state']=='running'
    assert p['analysis']['selection']['freeze']==file_sha(D/'freeze.json')
    assert frozen['history']==file_sha(D/'history.json') and frozen['questions']==file_sha(D/'questions.jsonl')
    assert frozen['tokenizer']==file_sha(MODEL/'tokenizer.json')
    assert all(file_sha(ROOT/n)==h for n,h in frozen['code'].items())
    for folder,value in read(D/'history.json')['parents'].items():
        assert all(file_sha(D.parent/folder/n)==h for n,h in value['files'].items())
    return frozen['sites']


def measure(m,sites,questions):
    t=m.t
    old,answers,native,baselines=load_inputs(questions)
    wanted={q['case_id']:q for q in questions}
    picked={x['case']:x for x in sites}
    hist={key:{cid:[] for cid in answers} for key in sweep.CAL}
    donors={cid:t.as_tensor(widen(native[q['donor']][1]),device='cuda',dtype=t.bfloat16) for cid,q in wanted.items()}
    counters=Counter();storage={}
    with patch.object(sweep,'capture_raw',capture_site(storage,picked,counters)):
        logits,checks,traces=sweep.sweep(m,old,wanted,hist,0,sweep.CAL,donors,native,calibration=True)
    assert set(storage)==set(picked) and len(counters)==16 and all(v==40 for v in counters.values())
    archived={q['case']:q for q in read(PARENT/'calibration.json')['cases']}
    payload={};checks_saved={}
    with np.load(PARENT/'calibration-fields.npz',allow_pickle=False) as prev:
        for i,q in enumerate(questions):
            cid=q['case_id']
            assert np.array_equal(baselines[cid],logits[cid]['native']) and np.array_equal(prev[f'{i}_native_vocab'],logits[cid]['native'])
            assert np.array_equal(prev[f'{i}_native_early_fields'],traces[cid]['native']['early_fields'])
            assert all(checks[cid]['early_native'])
            for arm in sweep.CAL:
                u=np.asarray(traces[cid][arm]['dose'],np.float32)
                assert np.array_equal(u,np.asarray(archived[cid]['dose'][arm],np.float32))
            payload[f'{i}_native_vocab']=logits[cid]['native']
            payload[f'{i}_native_early_fields']=np.asarray(traces[cid]['native']['early_fields'])
            checks_saved[cid]=dict(logits=True,b20=True,all_dose_scalars=True)
    for i,site in enumerate(sites):
        captured=storage[site['case']]
        for key in ('endpoints','direction','q','k','v','attention'):
            payload[f'site_{i}_{key}']=captured[key]
        payload[f'site_{i}_old_endpoints']=np.stack([e for _,_,e in captured['tried']])
        payload[f'site_{i}_old_scales']=np.array([s for s,_,_ in captured['tried']],np.float32)
        payload[f'site_{i}_old_norms']=np.array([n for _,n,_ in captured['tried']],np.float32)
    np.savez_compressed(D/'site-fields.npz',**payload)
    save(D/'capture.json',dict(cases=checks_saved,sites=sites,raw=file_sha(D/'site-fields.npz'),rerun_continuations=0))
    print('Original 8 vocabularies, 16 full dose arrays, 4 new site vectors verified. Exact scale analysis starts.',flush=True)
    findings=[]
    for i,site in enumerate(sites):
        v=storage[site['case']];base,blocked,selected=widen(v['endpoints'])
        actual=blocked-base; direction=v['direction']; old=v['tried']
        scalars=[rank(s) for s,_,_ in old]
        result=proof(base,actual,direction,scalars)
        cuda=validate_cuda(t,base,actual,direction,result)
        baseline=t.as_tensor(base,device='cuda'); end=t.as_tensor(selected,device='cuda'); before=t.as_tensor(blocked,device='cuda')
        native_actual=float((before-baseline).norm()); old_chosen=float((end-baseline).norm())
        assert abs(native_actual-site['parent_actual'])<1e-7 and abs(old_chosen-site['parent_sham'])<1e-7
        findings.append(site|dict(lane=v['lane'],site_index=i,old=[dict(rank=k,norm=n) for k,(_,n,_) in zip(scalars,old,strict=True)],proof=result,cuda=cuda))
        print(i+1,'/',len(sites),site['noun'],site['request'],result['status'],flush=True)
    save(D/'scale-proofs.json',findings)
    f={r['case']:r for r in findings}
    rows=[]
    for i,q in enumerate(questions):
        a=answers[q['case_id']];k=q['case_id']
        rows.append(q|dict(output=a['output'],first_id=a['first_id'],eos=a['eos'],generated_tokens=a['generated_ids'],
            status=f[k]['proof']['status'] if k in f else 'native_sentinel',site=f.get(k),
            b20_original_bits=payload[f'{i}_native_early_fields'][0,2,:4].tolist(),first_step_exact=True,measured=True))
    write_lines(D/'case_results.jsonl',rows)
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],matched_vocab=len(questions),sites=len(sites),
        failed_sites_status={r['case']:r['proof']['status'] for r in findings if r['failed']},
        direction_pass_count=sum(r['proof']['native_directional_pass'] for r in findings if r['failed']),
        new_prefixes=0,causal_generation=0))


def run():
    sites=inputs();qs=lines(D/'questions.jsonl')
    tmp=checked_dir(D/'tmp',512*2**20,operation='中间查询复采缓存')
    for name in ('TEMP','TMP','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR'):os.environ[name]=str(tmp)
    os.environ['HF_HUB_OFFLINE']='1'
    sys.path.insert(0,str(ROOT/'tests/glm5'))
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import checked_model_snapshot
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    from colon_attain_solver import bench

    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Prepare review of 2 failed + 2 matched framed queries. Original 8x80.',flush=True)
        assert bench()['enumerated']==1527
        check_arithmetic()
        checked_model_snapshot()
        with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
            engine=Engine()
            try:
                assert all(engine.tok.encode(q['actual_input'],add_special_tokens=False)==q['input_ids'] for q in qs)
                print('Native engine ready, calibrating 40 levels',flush=True)
                measure(engine,sites,qs)
            except Exception:
                traceback.print_exc(file=log);raise
            finally:
                engine.close()
