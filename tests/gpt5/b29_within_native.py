"""Extended-layout native/edited donor branches and independently evolving cache recipients."""
from contextlib import redirect_stdout
from functools import partial
import os
import time
from unittest.mock import patch
import numpy as np
from b29_within_layout import D,PARENT,SRC,ROOT,MODES,ARMS,read,rows,write_rows,save,digest,file_sha,checked_dir
from b29_cache_native import chunks,projected,post,finish,bits
from b29_cache_metrics import measure,metrics

PAIR={'noop':'native','native_cache':'native','restored':'native','head_cache':'head_full','rotate_cache':'rotate_full'}

def make_batch(m,questions,pilot):
    if not pilot:
        return [(p,list(range(p['n']))) for p in chunks(m,questions,True)]
    targets=set(read(D/'frame.json')['pilot']);out=[]
    for i,q in enumerate(questions):
        if q['case_id'] in targets:
            p=chunks(m,[q]*12,True)[0]
            out.append((p,[i%12]))
    return out

def run(m,questions,first,choices,punct,old,pilot):
    t=m.t
    from long_color_binding import progress
    label='pilot' if pilot else 'main'
    packs=make_batch(m,questions,pilot);tic=time.monotonic()
    for c,sel in packs:
        c['cached']=[];c['compare']={a:[] for a in PAIR};c['outside']=[]
    for bi in range(40):
        with m.block(bi) as layer:
            for c,sel in packs:
                states={};donors=[];prefix_ok=[];full_last={};pos=c['pos']
                for arm in (MODES[0],) if bi<30 else (*ARMS,*PAIR):
                    receiver=arm in PAIR
                    x=c['x'].get(arm,c['x']['native']).cuda()
                    if receiver and x.shape[1]==1:
                        base=c['x']['native'].cuda().clone()
                        base[:,-1]=x[:,0];x=base
                    q,k,v=m.qkv(layer,x,m.rope(x,pos))
                    if bi>=30 and not receiver:
                        donors.append(t.stack((k[:,:,-2].clone(),v[:,:,-2].clone()),1))
                        if arm=='native':base_kv=(k,v)
                        else:
                            match=t.ones(12,dtype=t.bool,device='cuda')
                            for actual,ref in zip((k,v),base_kv):
                                same=(actual[:,:,:-2]==ref[:,:,:-2]).all(-1).all(1)
                                match&=(same|~c['valid'][:,:-2]).all(1)
                            prefix_ok.append(match)
                    if receiver:
                        for fi,kv in enumerate((k,v)):
                            if arm=='noop':
                                kv[:,:,-2]=kv[:,:,-2].clone()
                            else:
                                a={'head_cache':1,'rotate_cache':2,'restored':1,'native_cache':0}[arm]
                                kv[:,:,-2]=donors[a][:,fi]
                                if arm=='restored':kv[:,:,-2]=donors[0][:,fi]
                    z=m.attention(layer,q,k,v,c['mask']).reshape_as(x)
                    if bi==29:
                        pp,dose,original,masked=projected(m,layer,c,x,q,k,v,z,-2)
                        c['dose']=dose.cpu().tolist()
                        c['head128']=bits(t,t.stack((original,masked),1)[sel])
                        for key,o in zip(ARMS,('native','head','rotate')):
                            states[key]=finish(layer,pp[o]).cpu()
                    else:
                        y=finish(layer,post(m,layer,x,z))
                        if bi>=30:
                            if receiver:c['compare'][arm].append((y[:,-1]==full_last[PAIR[arm]]).all(-1)[sel].cpu().tolist())
                            else:full_last[arm]=y[:,-1].clone()
                        states[arm]=(y[:,-1:].contiguous() if receiver else y).cpu()
                if bi>=30:
                    c['cached'].append(bits(t,t.stack(donors,1)[sel]))
                    c['outside'].append(t.stack(prefix_ok).all(0)[sel].cpu().tolist())
                c['x']=states
        if bi in (0,9,19,29,34,39):progress(label+' same-layout direct, transfer and restore',bi+1,40,tic,m)
    result=[];vocab={};files=[];all_cache=[];all_heads=[];parent_data={}
    for j,(c,sel) in enumerate(packs):
        zz={a:m.logits(c['x'][a][:,-1].cuda())[sel] for a in MODES}
        data={a:bits(t,v) for a,v in zz.items()}
        base=measure(zz['native'],choices,punct)
        stats={a:metrics(base,measure(z,choices,punct)) for a,z in zz.items()}
        path=label+'-vocab-'+str(j).zfill(3)+'.npz';files.append(path)
        cases=[c['qq'][i] for i in sel]
        arrays={'ids':np.array([q['case_id'] for q in cases]),'native':data['native']}
        arrays.update({a:np.bitwise_xor(data['native'],data[a]) for a in MODES if a!='native'})
        np.savez_compressed(D/path,**arrays)
        all_cache.append(np.stack(c['cached'],axis=1));all_heads.append(c['head128'])
        for i,(lane,q) in enumerate(zip(sel,cases,strict=True)):
            k=q['case_id'];parent=old[k];name=parent['source_file'];n=parent['source_row']
            if name not in parent_data:
                with np.load(PARENT/name) as z:
                    ref=z['native'];parent_data[name]=(z['ids'].tolist(),{a:ref if a=='native' else np.bitwise_xor(ref,z[a]) for a in ARMS})
            ids,prev=parent_data[name];assert ids[n]==k
            doses=c['dose'][lane];refdose=first[k]['doses']
            outside=all(row[i] for row in c['outside'])
            trace={a:next((30+layer for layer,rr in enumerate(c['compare'][a]) if not rr[i]),None) for a in PAIR}
            flags={'first':first[k]['ok'],'parent_second':all(np.array_equal(data[a][i],prev[a][n]) for a in ARMS),
                   'dose':doses[0]>=.01 and .9<=doses[1]/doses[0]<=1.1,'outside':outside,
                   'sham':np.array_equal(data['native'][i],data['noop'][i]),'physical':np.array_equal(data['native'][i],data['restored'][i]),
                   'native_donor':np.array_equal(data['native'][i],data['native_cache'][i]),
                   'head_reproduced':np.array_equal(data['head_full'][i],data['head_cache'][i]),
                   'rotate_reproduced':np.array_equal(data['rotate_full'][i],data['rotate_cache'][i])}
            result.append({f:q[f] for f in ('case_id','sense','noun','prompt','input_ids','frame','span','expected','panel','first','second')}|
                dict(eligible=all(flags.values()),checks=flags,first_divergence=trace,original_prompt_dose=refdose,extended_dose=doses,
                     parent_full_match={a:np.array_equal(data[a][i],prev[a][n]) for a in ARMS},
                     source_file=path,source_row=i,metrics={a:stats[a][i] for a in MODES}))
            for z in result[-1]['metrics'].values():
                for tid in (q['first'],z['top'],z['runner']):vocab[str(tid)]=m.tok.decode([tid],skip_special_tokens=False)
    cache=label+'-cache.npz'
    np.savez_compressed(D/cache,ids=[q['case_id'] for q in result],layers=np.arange(30,40),arms=['native','head','rotate'],fields=['K_after_RoPE','V'],kv=np.concatenate(all_cache),head128=np.concatenate(all_heads))
    write_rows(D/(label+'-cases.jsonl'),result)
    return result,files,cache,vocab

def collect():
    cfg=read(D/'protocol.json');assert digest(cfg)==read(D/'preflight.json')['plan_sha256'] and read(D/'registration.json')['state']=='running'
    assert all(file_sha(ROOT/k)==v for k,v in cfg['analysis']['selection']['versions'].items())
    assert file_sha(D/'questions.jsonl')==cfg['dataset']['content_sha256']
    checked_dir(D,1536*2**20,operation='同布局缓存供受体验证')
    scratch=checked_dir(D/'tmp',100*2**20,operation='专用临时目录')
    for k,n in [('TEMP',''),('TMP',''),('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')]:os.environ[k]=str(scratch/n)
    os.environ['HF_HUB_OFFLINE']='1'
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import checked_model_snapshot
    from shared.dist_protocol.mechanism_trace import GpuLease
    from safetensors import safe_open
    qq=rows(D/'questions.jsonl');first=read(D/'first-step.json')
    old={r['case_id']:r for r in rows(PARENT/'case_results.jsonl')}
    choices=read(SRC/'protocol.json')['analysis']['selection']['choices'];pt=read(PARENT/'capture.json')['punctuation_ids']
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as out,redirect_stdout(out):
        print('Checking 3 pilot cases before the 78-row panel. BF16 CUDA 12x64.',flush=True)
        checked_model_snapshot();tic=time.monotonic()
        with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
            m=Engine()
            try:
                assert all(m.tok.encode(q['prompt'],add_special_tokens=False)==q['input_ids'] for q in qq)
                pr,pf,pc,pv=run(m,qq,first,choices,pt,old,True)
                ok=all(r['eligible'] for r in pr)
                save(D/'pilot.json',dict(passed=ok,cases=[(r['case_id'],r['checks'],r['first_divergence']) for r in pr],files=pf,cache=pc))
                print('Pilot passed',sum(r['eligible'] for r in pr),'of',len(pr),flush=True)
                if ok:
                    checked_dir(D,900*2**20,operation='完整面板原值')
                    results,files,cache,vocab=run(m,qq,first,choices,pt,old,False)
                else:results,files,cache,vocab=pr,pf,pc,pv
                write_rows(D/'case_results.jsonl',results);save(D/'tokens.json',vocab)
                save(D/'capture.json',dict(run=read(D/'registration.json')['id'],files=files,cache=cache,pilot_pass=ok,snapshot=cfg['acquisition']['model_snapshot'],punctuation_ids=pt,seconds=time.monotonic()-tic))
                print('Rows',len(results),'eligible',sum(r['eligible'] for r in results),flush=True)
            finally:m.close()
