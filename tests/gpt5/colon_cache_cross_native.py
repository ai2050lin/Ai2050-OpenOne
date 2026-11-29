"""Cross saved colon cache with actual visible second IDs at the original kernel shape."""
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import patch
import os,time
import numpy as np
from colon_cache_cross import D,PARENT,ARMS,read,rows,write_rows,save,file_sha,digest,checked_dir
from colon_cache_cross_metrics import top,score
from b29_cache_native import chunks,bits

def prefix(m,qq,prior,label):
    from long_color_binding import progress
    tic=time.monotonic();t=m.t;packs=chunks(m,qq,True)
    for p in packs:
        p['common']=[];p['raw']=[];p['second_ids']=[];p['clean_col']=[];p['values']=[{} for _ in range(p['n'])]
        p['checks']=[dict(archive_prefix=True,colon_normal=True,cache_bits=True,normal_second=True,no_op=True,old_diagonal=True) for _ in range(p['n'])]
        loaded={}
        for i,q in enumerate(p['qq']):
            r=prior[q['case_id']]
            if r['kv_file'] not in loaded:
                with np.load(PARENT/r['kv_file']) as z:loaded[r['kv_file']]=(z['ids'],z['kv'])
            ids,kv=loaded[r['kv_file']];assert ids[r['row']]==q['case_id']
            p['raw'].append(kv[r['row']]);p['second_ids'].append([r['arms'][a]['ids'][0] for a in ARMS])
            if i<p['n']:p['checks'][i]['archive_prefix']=all(r['checks'][k] for k in ('prefix','visible','restore','dose','second'))
        p['raw']=np.stack(p['raw']);p['vis']=t.cat((p['valid'],t.ones_like(p['valid'][:,:1])),1)[:,None,None,:]
    for b in range(40):
        with m.block(b) as l:
            for p in packs:
                x=p['x']['native'].cuda();q,k,v=m.qkv(l,x,m.rope(x,p['pos']))
                p['common'].append((k[:,:,:-1].contiguous().cpu(),v[:,:,:-1].contiguous().cpu()))
                p['clean_col'].append((k[:,:,-1:].contiguous().cpu(),v[:,:,-1:].contiguous().cpu()))
                observed=np.stack([bits(t,k[:,:,-1]),bits(t,v[:,:,-1])],1)
                eq=np.all(observed==p['raw'][:,b,0],axis=(1,2,3))
                for i,c in enumerate(p['checks']):c['colon_normal']&=bool(eq[i])
                att=m.attention(l,q,k,v,p['mask']);p['x']['native']=m.residual(l,x,att).cpu()
        if b in (0,9,19,29,39):progress(label+' shared native prompt',b+1,40,tic,m)
    files={}
    for p in packs:
        logits=bits(t,m.logits(p['x']['native'][:,-1].cuda()))
        for i,r in enumerate(p['qq'][:p['n']]):
            where=r['parent_index'];name=where['vocab']
            if name not in files:
                with np.load(PARENT.parent/'colon_reread_v1'/name) as z:files[name]=(z['ids'],z['native'])
            ids,words=files[name];j=where['row'];assert ids[j]==r['case_id']
            p['checks'][i]['normal_second']&=np.array_equal(words[j],logits[i])
        del p['x']
    return packs

def slots(p, diagonal, m):
    jobs=[]
    for arm in (range(4) if diagonal else range(3)):
        index=0 if arm==3 else arm
        per=[]
        for i,ws in enumerate(p['second_ids']):
            own=ws[index]
            seq=[own] if diagonal else list(dict.fromkeys(w for w in ws if w!=own))
            per.append(seq if diagonal or all(p['checks'][min(i,p['n']-1)].values()) else [])
        for slot in range(max(map(len,per),default=0)):
            active=[i for i,rr in enumerate(per[:p['n']]) if slot<len(rr)]
            words=[rr[slot] if slot<len(rr) else ws[index] for rr,ws in zip(per,p['second_ids'])]
            if not active:continue
            ids=m.t.tensor(words,device='cuda',dtype=m.t.long)[:,None]
            jobs.append(dict(arm=arm,active=active,words=words,h=m.decoder.embed_tokens(ids).cpu()))
    return jobs

def run_cells(m,packs,diagonal,label):
    from long_color_binding import progress
    tic=time.monotonic();t=m.t
    for p in packs:p['jobs']=slots(p,diagonal,m)
    for b in range(40):
        with m.block(b) as l:
            for p in packs:
                pk,pv=[v.cuda() for v in p['common'][b]]
                for arm in range(4 if diagonal else 3):
                    jobs=[j for j in p['jobs'] if j['arm']==arm]
                    if not jobs:continue
                    if arm==3:
                        ck,cv=[x.cuda() for x in p['clean_col'][b]]
                    else:
                        data=np.ascontiguousarray(p['raw'][:,b,arm]);device=t.from_numpy(data).view(t.bfloat16).cuda()
                        eq=(bits(t,device)==data).reshape(12,-1).all(1)
                        for i,c in enumerate(p['checks']):c['cache_bits']&=bool(eq[i])
                        ck,cv=device[:,0,:,None,:],device[:,1,:,None,:]
                    for j in jobs:
                        h=j['h'].cuda();q,k,v=m.qkv(l,h,m.rope(h,p['pos'][:,-1:]+1))
                        att=m.attention(l,q,t.cat((pk,ck,k),2),t.cat((pv,cv,v),2),p['vis'])
                        j['h']=m.residual(l,h,att).cpu()
        if b in (0,9,19,29,39):progress(label,b+1,40,tic,m)
    for p in packs:
        for j in p.pop('jobs'):
            out=bits(t,m.logits(j['h'][:,-1].cuda()))
            for i in j['active']:
                word=j['words'][i];arm=j['arm']
                if arm==3:p['checks'][i]['no_op']&=np.array_equal(out[i],p['values'][i]['native',word])
                else:
                    key=(ARMS[arm],word);assert key not in p['values'][i];p['values'][i][key]=out[i].copy()

def stage(m,qq,label,pilot_rows,pilot_words):
    pilot=label=='pilot';prior={r['case_id']:r for r in (pilot_rows if pilot else rows(PARENT/'case_results.jsonl'))}
    packs=prefix(m,qq,prior,label);run_cells(m,packs,True,label+' calibrate diagonals')
    pi={r['case_id']:r for r in pilot_rows}
    for p in packs:
        for i,r in enumerate(p['qq'][:p['n']]):
            cid=r['case_id'];check=p['checks'][i]
            for ai,a in enumerate(ARMS):
                w=p['second_ids'][i][ai];v=p['values'][i][a,w]
                check['old_diagonal']&=top(v)==prior[cid]['arms'][a]['trace'][1]
                if cid in pi:
                    j=pi[cid]['row']
                    check['pilot_full']=check.get('pilot_full',True) and np.array_equal(v,pilot_words[a][j]) and np.array_equal(v,pilot_words['live_'+a][j])
    ok=all(all(c.values()) for p in packs for c in p['checks'])
    if not pilot or ok:run_cells(m,packs,False,label+' crossed cache and visible word')
    out=[];files=[]
    for b,p in enumerate(packs):
        checked_dir(D,350*2**20,operation='第三步全词表交叉原值')
        arrays=[];cids=[];arms=[];tokens=[];name=f'{label}-third-{b:03d}.npz'
        for i,r in enumerate(p['qq'][:p['n']]):
            ws=p['second_ids'][i];v=p['values'][i];checks=p['checks'][i]
            eligible=(ok if pilot else True) and all(checks.values()) and len(v)==3*len(set(ws))
            distances,eff=score(v,ws) if eligible else ({},None)
            base=v['native',ws[0]];cells=[]
            for (a,w),z in v.items():
                j=len(arrays);arrays.append(z if (a,w)==('native',ws[0]) else np.bitwise_xor(base,z))
                cids.append(r['case_id']);arms.append(a);tokens.append(w)
                top2=top(z);cells.append(dict(cache=a,word=w,sources=[ARMS[k] for k,s in enumerate(ws) if w==s],at=j,top=top2,
                    winner=m.tok.decode([top2[0]]),runner=m.tok.decode([top2[2]]),kl=distances.get((a,w))))
            out.append(dict(r,ids=ws,words=[m.tok.decode([w]) for w in ws],eligible=bool(eligible),checks=checks,effects=eff,
                fields=name,cells=cells,parent_raw={a:prior[r['case_id']]['arms'][a]['raw'] for a in ARMS},missing=[] if eligible else ['校准或全交叉门未过']))
        np.savez_compressed(D/name,ids=np.array(cids),arms=np.array(arms),words=np.array(tokens),data=np.stack(arrays));files.append(name)
    return out,files,ok

def run():
    from long_color_binding import checked_model_snapshot
    from shared.dist_protocol.mechanism_trace import GpuLease
    from safetensors import safe_open
    import torch as t
    from kv_bf_q14 import Engine
    plan=read(D/'protocol.json');assert digest(plan)==read(D/'preflight.json')['plan_sha256'] and read(D/'registration.json')['state']=='running'
    assert file_sha(D/'questions.jsonl')==plan['dataset']['content_sha256']
    for n,h in plan['analysis']['selection']['versions'].items():assert file_sha(Path(__file__).with_name(n))==h
    scratch=checked_dir(D/'tmp',2*2**30,operation='原生冒号缓存与可见词交叉')
    for k,n in [('TEMP',''),('TMP',''),('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor')]:os.environ[k]=str(scratch/n)
    os.environ['HF_HUB_OFFLINE']='1'
    pilot=rows(PARENT/'pilot-cases.jsonl');pilotids={r['case_id'] for r in pilot}
    with np.load(PARENT/'pilot-third-vocab-000.npz') as z:ref={k:z[k] for k in z.files}
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        tic=time.monotonic();print('Starting four discovery-only pilot cases.',flush=True);checked_model_snapshot()
        with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
            m=Engine()
            try:
                rs,files,ok=stage(m,pilot,'pilot',pilot,ref);write_rows(D/'pilot-cases.jsonl',rs);save(D/'pilot.json',dict(passed=bool(ok),checks=[r['checks'] for r in rs]))
                print('Pilot passed',ok,flush=True)
                qq=rows(D/'questions.jsonl')
                if ok:
                    rs,more,all_ok=stage(m,qq,'main',pilot,ref);files+=more
                    # Audit the complete crossed vocabulary for pilot rows in both sweeps.
                    prows={r['case_id']:r for r in rows(D/'pilot-cases.jsonl')}
                    for r in rs:
                        if r['case_id'] not in pilotids:continue
                        p=prows[r['case_id']]
                        with np.load(D/r['fields']) as z, np.load(D/p['fields']) as zz:
                            arr=z['data'];parr=zz['data'];ix={(x['cache'],x['word']):x['at'] for x in p['cells']}
                            repeated=all(np.array_equal(arr[x['at']],parr[ix[x['cache'],x['word']]]) for x in r['cells'])
                        r['checks']['pilot_repeat']=bool(repeated);r['eligible']&=bool(repeated)
                        if not repeated:r['missing'].append('试跑交叉词表与主运行不同')
                ix={r['case_id']:r for r in rs};write_rows(D/'case_results.jsonl',[ix.get(q['case_id'],dict(q,eligible=False,fields=None,cells=[],effects=None,missing=['发现试跑未过，未采集本题'])) for q in qq])
                save(D/'capture.json',dict(run=read(D/'registration.json')['id'],pilot_pass=bool(ok),files=files,measured=len(rs),seconds=time.monotonic()-tic))
                print('Completed',len(rs),'measured',sum(r['eligible'] for r in rs),'eligible',flush=True)
            finally:m.close()

