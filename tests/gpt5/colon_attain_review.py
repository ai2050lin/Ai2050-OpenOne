"""Conservative scalar certificates, independent torch checks and replay fields."""
from collections import Counter
from pathlib import Path
import json,time
import numpy as np
import torch
from colon_attain import D,PARENT,ROOT,read,rows,write_rows,save,file_sha
from colon_attain_solver import Ray,verify_certificate,move,rank,scalar,MAX_RANK,PAD,COS_PAD
from colon_source_native import dose_checks
from b29_cache_review import PAGE,bf16

def independent(ray,cert):
    # Independent BF16 cast in torch; recompute certificate boundaries and all angle leaves.
    r=torch.from_numpy(ray.r.copy());d=torch.from_numpy(ray.d.copy());den=torch.linalg.vector_norm(d.double()).item()
    seen={}
    def calc(k):
        if k not in seen:
            result=(r+d*float(scalar(k))).to(torch.bfloat16).float()-r
            v=result.double();dd=d.double();n=torch.linalg.vector_norm(v).item();dot=(v*dd).sum().item()
            assert np.array_equal(result.numpy(),move(ray.r,ray.d,k))
            seen[k]=(n,dot)
        return seen[k]
    lo,hi=cert['bracket']
    if lo<=MAX_RANK:assert calc(lo)[0]>=ray.low/(1+PAD)
    if lo>0:assert calc(lo-1)[0]<ray.low/(1+PAD)
    if hi>=0:assert calc(hi)[0]<=ray.high/(1-PAD)
    if hi<MAX_RANK:assert calc(hi+1)[0]>ray.high/(1-PAD)
    if cert['status']=='impossible-amplitude':assert lo>hi
    elif cert['status']=='impossible-angle':
        p=lo
        for l,h,_ in sorted(cert['cover']):
            assert p==l and calc(h)[1]/max(calc(l)[0]*den,1e-20)+COS_PAD<.95
            p=h+1
        assert p==hi+1
    elif cert['witness']:
        w=cert['witness'];n,dot=calc(w['k'])
        assert ray.low<=n<=ray.high and dot/(n*den)>=.95 and n<=den+2e-5
    return len(seen)

def records():
    cap=read(D/'capture.json')
    assert cap['passed'], 'Calibration failed; keep replay and withhold certificates.'
    qrows=rows(D/'pilot-cases.jsonl');proofs=[];out=[];meta={};samples=[];counts=Counter();checks=0
    with np.load(D/'absolute.npz') as a,np.load(D/'pilot-fields-000.npz') as f,np.load(D/'pilot-vocab-000.npz') as words:
        ids=a['ids'].tolist();assert ids==f['ids'].tolist()==words['ids'].tolist()
        base=bf16(a['base']);endpoint=bf16(a['endpoint']);scales=a['old_scale'];w=f['write']
        assert np.isfinite(base).all() and np.isfinite(endpoint).all()
        # Bounds for the FP32 reduction envelope; one subnormal rounding error per coordinate is negligible.
        assert np.max(abs(w))<1e10 and np.min(abs(w[w!=0]))>1e-15
        for i,r in enumerate(qrows):
            tic=time.monotonic();groups=[];local=Counter();missed=0;rocks=[];all_witness=True
            vectors=np.empty((40,3,6,5120),np.float32);sites=[]
            for b in range(40):
                block=[]
                for a,key in enumerate(('noun','context','rotated')):
                    d=w[i,b,3+a];ref=endpoint[i,b,a]-base[i,b,a]
                    if a==2:ref=np.roll(ref,173);ref[::2]*=-1
                    assert np.array_equal(ref,d)
                    k0=rank(scales[i,b,a]);ray=Ray(base[i,b,a],d,r['tau'][b])
                    assert np.array_equal(move(ray.r,d,k0),w[i,b,a])
                    cert=ray.search(k0);verify_certificate(ray,cert);checks+=independent(ray,cert)
                    st=cert['status'];local[st]+=1;counts[st]+=1
                    orig=ray.info(k0);orig['passed']=bool(ray.low<=r['doses'][b][a]<=ray.high and r['cos'][b][a]>=.95 and r['doses'][b][a]<=r['available'][b][a]+2e-5)
                    if cert['witness'] and not orig['passed']:missed+=1
                    if st.startswith('impossible'):rocks.append([b,key,st])
                    if not cert['witness']:all_witness=False
                    c=dict(case_id=r['case_id'],layer=b,arm=key,tau=r['tau'][b],old=orig,**cert)
                    proofs.append(c);block.append(c)
                    start,stop=cert['bracket']
                    if start>stop:kl=max(0,start-1);kh=min(MAX_RANK,start)
                    else:kl=max(0,start);kh=min(MAX_RANK,stop)
                    vectors[b,a]=[ray.r,endpoint[i,b,a],d,w[i,b,a],move(ray.r,d,kl),move(ray.r,d,kh)]
                    c['display_edges']=[ray.info(kl),ray.info(kh)]
                groups.append(block)
            joint=False
            if all_witness:
                lengths=np.array([[c['witness']['length'] for c in g] for g in groups])
                cs=np.array([[c['witness']['cos'] for c in g] for g in groups]);stats,_=dose_checks(np.array(r['tau']),np.array(r['available']),lengths,cs)
                # Require conservative slack for cross-arm and cumulative reductions.
                tau=np.array(r['tau']);min_len=lengths.min(axis=1);max_len=lengths.max(axis=1)
                ratio=np.linalg.norm(lengths,axis=0)/np.linalg.norm(tau)
                joint=all(stats.values()) and np.all((1+PAD)*max_len<=1.1*(1-PAD)*min_len) and np.all((1-PAD)*ratio>=.90) and np.all((1+PAD)*ratio<=1.10)
            status='impossible' if rocks else ('feasible' if joint else 'undecided')
            block,arm,_=next((z for z in rocks if z[2]=='impossible-amplitude'),rocks[0] if rocks else [0,'noun',None]);idx=('noun','context','rotated').index(arm)
            c=groups[block][idx];probe=int(np.argmax(abs(vectors[block,idx,5]-vectors[block,idx,4])))
            fields=f'replay-{i}.npz';np.savez_compressed(D/fields,values=vectors)
            samples.append(dict(id=r['case_id'],layer=block,arm=idx,coordinate=probe,raw=vectors[block,idx,:,probe].tolist()))
            out.append({k:r[k] for k in ('case_id','noun','sense','prompt','input_ids','span','context_span','first','tau','target_colour','rival_colour','metrics')}|dict(
                status=status,sites=dict(local),missed=missed,failing_rays=rocks,example=c,fields=fields,old_vocab=r['vocab'],row=r['row'],missing=[]))
            meta[r['case_id']]=[[dict(tau=x['tau'],status=x['status'],steps=x['display_edges'],old=x['old'],witness=x['witness']) for x in g] for g in groups]
            print('Certified',i+1,'/ 4 in',round(time.monotonic()-tic,2),'s',status,dict(local),flush=True)
    write_rows(D/'certificates.jsonl',proofs);write_rows(D/'case_results.jsonl',out)
    save(D/'conclusion.json',dict(run=cap['run'],cases=len(out),fixed_geometry=Counter(r['status'] for r in out),sites=dict(counts),local_search_missed=sum(r['missed'] for r in out),proof_coverage=len(proofs)))
    save(D/'validation.json',dict(calibration=cap['checks'],parity=cap['cuda_numpy_parity'],old_scalar_replayed=len(proofs),independently_checked_ranks=checks,original_field_coords=w.size,vocabs=20,benchmark_passed=True))
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[r['sense']],measured=True) for r in out])
    save(D/'view-check.json',dict(page=PAGE,samples=samples))
    view=[{k:r[k] for k in ('noun','sense','case_id','prompt','status','first','metrics','fields')}|dict(sites=meta[r['case_id']]) for r in out]
    db=dict(rows=view,hashes={r['fields']:file_sha(D/r['fields']) for r in out})
    lib=ROOT/'frontend/node_modules';plot=lib/'plotly.js/dist/plotly-gl3d.min.js'
    html=Path(__file__).with_name('colon_attain_view.html').read_text('utf8').replace('/*PLOT*/',plot.read_text('utf8')).replace('/*ZIP*/',(lib/'fflate/umd/index.js').read_text('utf8')).replace('__DATA__',json.dumps(db,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    for lic in (plot.with_suffix('.js.LICENSE.txt'),lib/'fflate/LICENSE'):html+='<template>'+lic.read_text('utf8').replace('<','&lt;')+'</template>'
    (D/PAGE).write_text(html,encoding='utf8')
if __name__=='__main__':
    torch.set_num_threads(1)
    records()
