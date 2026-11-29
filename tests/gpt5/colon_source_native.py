"""Deliver common, non-extrapolated source-derived directions in the original BF16 model."""
from contextlib import redirect_stdout
from functools import partial
import os
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from colon_source_dose import D, PARENT, ARMS, read, rows, save, write_rows, checked_dir, file_sha, digest
from colon_reread_native import probabilities, summaries, chunks, bits, bf16, logprob, rotate

def deliver(t, base, direction, target):
    origin=base.float(); norm=direction.norm(dim=-1)
    lower=t.zeros_like(target);upper=t.ones_like(target);best=base.clone()
    error=target.clone();scale=(target/norm.clamp_min(1e-20)).clamp(0,1)
    for _ in range(11):
        trial=(origin+direction*scale[:,None]).to(base.dtype)
        length=(trial.float()-origin).norm(dim=-1)
        diff=(length-target).abs()
        use=(diff<error)&(length<=norm+1e-6)
        best=t.where(use[:,None],trial,best);error=t.where(use,diff,error)
        lower=t.where(length<=target,scale,lower);upper=t.where(length>target,scale,upper)
        scale=(lower+upper)*.5
    return best

def dose_checks(tau, raw, actual, cos):
    active=tau>=.01
    tol=np.where(active,.10*tau,.01)
    match=(abs(actual-tau[:,None])<=tol[:,None]).all(1)
    between=(np.ptp(actual,axis=1)<=np.where(active,.10*actual.min(1),.01))
    total=np.linalg.norm(tau)
    track=np.linalg.norm(actual,axis=0)
    support=bool((tau>=.05).sum()>=24 and total>=1)
    return dict(support=support,matched=bool(match.all() and between.all() and total>0 and np.all(abs(track/total-1)<=.10)),
                within=bool(np.all(actual<=raw+2e-5)),alignment=bool(np.all(cos[active]>=.95))), dict(
                target_bad=np.flatnonzero(~match).tolist(),pair_bad=np.flatnonzero(~between).tolist(),
                angle_bad=np.flatnonzero(active & (cos.min(1)<.95)).tolist())

def sweep(m, qq, label, choices, punct):
    from long_color_binding import progress
    t=m.t;packs=chunks(m,qq,True);tic=time.monotonic()
    for c in packs:
        ctx=t.zeros_like(c['span'])
        for i,r in enumerate(c['qq']):
            off=63-len(r['input_ids']);ctx[i,[off+j for j in r['context_span']]]=True
        c['spans']={'noun':c['span'],'context':ctx}
        c['masks']={}
        for a,v in c['spans'].items():
            mask=c['mask'].clone();mask[:,0,-1]&=~v;c['masks'][a]=mask
        c['tau']=t.tensor([r['tau'] for r in c['qq']],dtype=t.float32,device='cuda')
        c.update(writes=[],stats=[],flags=[])
    for b in range(40):
        with m.block(b) as layer:
            for c in packs:
                n=c['n'];states={};vectors={};flags=[];errors=[];rest_change=None
                for arm in ARMS:
                    x=c['x'].get(arm,c['x']['native']).cuda()
                    q,k,v=m.qkv(layer,x,m.rope(x,c['pos']))
                    z=m.attention(layer,q,k,v,c['mask']).reshape_as(x)
                    post=x+layer.self_attn.o_proj(z)
                    if arm!='native':
                        kind='context' if arm=='context' else 'noun';mask=c['masks'][kind]
                        zedit=m.attention(layer,q,k,v,mask).reshape_as(x)
                        endpoint=(x+layer.self_attn.o_proj(zedit))[:,-1]
                        direction=endpoint.float()-post[:,-1].float()
                        if arm=='rotated':direction=rotate(direction)
                        w=probabilities(t,q,k,m,mask[:,0,-1])
                        errors.append(t.maximum((w.sum(-1)-1).abs().amax(1),(w*c['spans'][kind][:,None,:]).sum(-1).amax(1)))
                        original=post[:,-1].clone()
                        step=deliver(t,original,direction,c['tau'][:,b])
                        post[:,-1]=step
                        if arm=='restore':
                            post[:,-1]=original
                            rest_change=(post[:,-1]!=original).any(dim=1)
                        else:
                            move=step.float()-original.float()
                            vectors[arm]=(move,direction)
                    y=post+layer.mlp(layer.post_attention_layernorm(post))
                    if arm=='native':clean=y
                    else:
                        eq=(y[:,:-1]==clean[:,:-1]).all(-1)
                        flags.append((eq|~c['valid'][:,:-1]).all(-1))
                        if arm=='restore':flags.append((y[:,-1]==clean[:,-1]).all(-1))
                    states[arm]=y.cpu()
                c['x']=states
                active_arms=('noun','context','rotated')
                moved=t.stack([vectors[a][0] for a in active_arms],1)
                raw=t.stack([vectors[a][1] for a in active_arms],1)
                amp=moved.norm(dim=-1);available=raw.norm(dim=-1)
                cos=(moved*raw).sum(-1)/(amp*available).clamp_min(1e-20)
                c['writes'].append(t.cat((moved,raw),dim=1)[:n].cpu().numpy())
                c['stats'].append(t.stack((amp,available,cos),dim=1)[:n].cpu().numpy())
                c['flags'].append(t.stack((t.stack(flags).all(0).float(),t.stack(errors).amax(0),rest_change.float()),-1)[:n].cpu().numpy())
        if b in (0,9,19,29,39):progress(label+' matched sources',b+1,40,tic,m)
    result=[];files=[];cache={}
    for j,c in enumerate(packs):
        n=c['n'];group=c['qq'][:n];ids=[q['case_id'] for q in group]
        logits={a:bits(t,m.logits(c['x'][a][:,-1].cuda())[:n]) for a in ARMS};base=logits['native']
        field=label+'-fields-'+str(j).zfill(3)+'.npz';vocab=label+'-vocab-'+str(j).zfill(3)+'.npz';files.extend((field,vocab))
        stats=np.stack(c['stats'],1);flags=np.stack(c['flags'],1)
        np.savez_compressed(D/field,ids=ids,write=np.stack(c['writes'],1),stats=stats,flags=flags)
        np.savez_compressed(D/vocab,ids=ids,native=base,**{a:np.bitwise_xor(vv,base) for a,vv in logits.items() if a!='native'})
        for i,r in enumerate(group):
            tau=np.array(r['tau']);actual,natural,cos=stats[i].transpose(1,0,2)
            checks,fail=dose_checks(tau,natural,actual,cos)
            ref=r['parent_index'];name=ref['vocab'];idx=ref['row']
            if name not in cache:
                with np.load(PARENT/name) as z:cache[name]=(z['ids'].tolist(),z['native'].copy())
            assert cache[name][0][idx]==r['case_id']
            checks.update(parent=bool(np.array_equal(cache[name][1][idx],base[i])),first=bool(r['first_verified'] and r['first']==25),
                          restore=bool(np.array_equal(logits['restore'][i],base[i]) and not flags[i,:,2].any()),
                          prefix=bool(flags[i,:,0].all()),mask=bool(flags[i,:,1].max()<=2e-5))
            lp=logprob(bf16(base[i]))
            metrics={a:summaries(logits[a][i],lp,m.tok,choices,punct,r) for a in ARMS}
            result.append(dict(r,checks=checks,eligible=all(checks.values()),failed_layers=fail,metrics=metrics,
                doses=actual.tolist(),available=natural.tolist(),cos=cos.tolist(),max_mask_error=float(flags[i,:,1].max()),
                fields=field,vocab=vocab,row=i,missing=[]))
        c['writes'].clear()
    write_rows(D/(label+'-cases.jsonl'),result)
    return result,files

def run():
    cfg=read(D/'protocol.json');assert digest(cfg)==read(D/'preflight.json')['plan_sha256'] and read(D/'registration.json')['state']=='running'
    assert all(file_sha(Path(__file__).with_name(k))==v for k,v in cfg['analysis']['selection']['versions'].items())
    assert file_sha(D/'questions.jsonl')==cfg['dataset']['content_sha256']
    checked_dir(D,3*2**30,operation='逐层等幅两来源');scratch=checked_dir(D/'tmp',100*2**20,operation='专用缓存')
    for k,n in [('TEMP',''),('TMP',''),('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')]:os.environ[k]=str(scratch/n)
    os.environ['HF_HUB_OFFLINE']='1'
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import checked_model_snapshot
    from shared.dist_protocol.mechanism_trace import GpuLease
    from safetensors import safe_open
    from b29_within_layout import D as KC
    choices=read(PARENT/'capture.json')['choices'];punct=read(KC/'capture.json')['punctuation_ids']
    qq=rows(D/'questions.jsonl');pilot=set(read(D/'frame.json')['pilot']);tic=time.monotonic()
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Starting four-case calibration before main 172. CUDA BF16 12x64.',flush=True)
        checked_model_snapshot()
        with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
            m=Engine()
            try:
                assert all(m.tok.encode(r['prompt'],add_special_tokens=False)==r['input_ids'] for r in qq)
                pr,files=sweep(m,[r for r in qq if r['case_id'] in pilot],'pilot',choices,punct)
                ok=all(r['eligible'] for r in pr);save(D/'pilot.json',dict(passed=ok,checks={r['case_id']:r['checks'] for r in pr},files=files))
                print('Pilot',sum(r['eligible'] for r in pr),'of',len(pr),flush=True)
                active=pr
                if ok:
                    checked_dir(D,3*2**30,operation='主面板采集')
                    active,more=sweep(m,qq,'main',choices,punct);files+=more
                idx={r['case_id']:r for r in active}
                write_rows(D/'case_results.jsonl',[idx.get(q['case_id'],dict(q,eligible=False,checks={},metrics=None,missing=['四道发现试跑未全部过门，按冻结规则停采'])) for q in qq])
                save(D/'capture.json',dict(run=read(D/'registration.json')['id'],n=len(active),pilot_pass=ok,choices=choices,files=files,seconds=time.monotonic()-tic,
                    axes=['实加物名','实加相邻','实加旋转','自然物名方向','自然相邻方向','自然旋转方向'],arms=ARMS))
                print('Measured',len(active),'valid',sum(r['eligible'] for r in active),flush=True)
            finally:m.close()
