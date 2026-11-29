"""Score the predeclared request-specific identity alignment, including failed language frames."""
from collections import Counter
import numpy as np
from scipy.stats import rankdata
from fine_request_history import D,read,save,file_sha
from unaided_colour_memory import lines,write_lines

def unit(v):
    v=np.asarray(v,dtype=np.float64)
    size=np.linalg.norm(v)
    return v/size if size>1e-12 else np.zeros_like(v)

def centred_direction(v):
    v=np.asarray(v,dtype=np.float64)
    return unit(v-v.mean())

def residuals(data,fit):
    nfit=Counter(data[k]['expected'] for k in fit)
    fit=[k for k in fit if nfit[data[k]['expected']]>=2]
    groups=sorted({data[k]['expected'] for k in fit})
    y={k:centred_direction(v['measured']['fine']) for k,v in data.items()}
    x={k:centred_direction(v['measured']['group']) for k,v in data.items()}
    means={g:[np.mean([d[k] for k in fit if data[k]['expected']==g],axis=0) for d in (x,y)] for g in groups}
    dx=np.stack([x[k]-means[data[k]['expected']][0] for k in fit])
    dy=np.stack([y[k]-means[data[k]['expected']][1] for k in fit])
    sd=dx.std(axis=0);sd[sd<1e-9]=1.
    dx/=sd
    ridge=np.linalg.solve(dx.T@dx+np.eye(dx.shape[1]),dx.T@dy)
    vectors={}
    for k,v in data.items():
        if v['expected'] not in means:continue
        mx,my=means[v['expected']]
        vectors[k]=unit(y[k]-my-(x[k]-mx)/sd@ridge)
    return vectors,dict(fit=fit,means={k:[a.tolist(),b.tolist()] for k,(a,b) in means.items()},sd=sd.tolist(),ridge=ridge.tolist())

def read_reference(allowed):
    import json
    with (D/'readouts.jsonl').open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            if r['case_id'] in allowed:yield r

def score():
    cap=read(D/'capture.json');assert cap['passed']
    audit=read(D/'material.json');matches=read(D/'matches.json')
    qs=lines(D/'reference.jsonl');ref={q['id']:q for q in qs}
    fit=sorted(k for k,q in ref.items() if q['stage']=='fit')
    test=sorted(k for k,m in matches.items() if m['eligible'])
    reference={r['id']:r for r in read_reference({q['case_id'] for q in qs})}
    src,proof=residuals(reference,fit)
    sealed=[]
    for k in test:
        donor=matches[k]['donor']
        assert k not in fit and donor in fit and ref[donor]['expected']==ref[k]['expected'] and ref[k]['family_id']!=ref[donor]['family_id']
        sealed.append(dict(id=k,donor=donor,source=ref[k]['case_id'],wrong=ref[donor]['case_id'],own=src[k].tolist(),other=src[donor].tolist()))
    write_lines(D/'forecasts.jsonl',sealed);save(D/'forecast-seal.json',dict(hash=file_sha(D/'forecasts.jsonl'),reference_fit=proof,fit=fit,evaluation=test))
    records=[r for r in lines(D/'readouts.jsonl') if r.get('panel') in ('request','pilot')]
    threshold=all(audit['request']['frames'][str(f)]['individually_passed'] for f in (0,1))
    p={r['id']:r for r in lines(D/'forecasts.jsonl')};assert file_sha(D/'forecasts.jsonl')==read(D/'forecast-seal.json')['hash']
    n=len(test);colour=np.array([ref[k]['expected'] for k in test])
    ncol=len(set(colour.tolist()));sufficient=n>=24 and ncol>=3
    rng=np.random.default_rng(3260)
    boot=rng.integers(n,size=(50000,n)) if n else []
    perm=np.tile(np.arange(n),(3999,1))
    for g in sorted(set(colour.tolist())):
        idx=np.flatnonzero(colour==g);perm[:,idx]=np.stack([rng.permutation(idx) for _ in range(3999)])
    con={};fits={};out={}
    for f in (0,1):
        if not audit['request']['frames'][str(f)]['individually_passed'] or not n:continue
        arms={};actual={}
        for arm in ('color','shape'):
            data={r['id']:r for r in records if r['panel']=='request' and r['frame']==f and r['attribute']==arm}
            actual[arm]=data
            rv,details=residuals(data,fit);fits[f'{f}-{arm}']=details
            t=np.stack([rv[k] for k in test])
            own=np.stack([p[k]['own'] for k in test]);other=np.stack([p[k]['other'] for k in test])
            selfsim=(t*own).sum(1);wrong=(t*other).sum(1);identity=selfsim-wrong
            null=(t@own.T)[np.arange(n)[None,:],perm]-wrong
            ranks=[]
            for j,k in enumerate(test):
                r=data[k];v=r['measured']['fine'];u=reference[k]['measured']['fine']
                rank=float(centred_direction(rankdata(v))@centred_direction(rankdata(u)))
                ranks.append(rank)
                out[r['case_id']]=dict(source=p[k]['source'],wrong=p[k]['wrong'],donor=ref[p[k]['donor']]['noun'],own=float(selfsim[j]),mismatch=float(wrong[j]),identity=float(identity[j]),
                    rank=rank,same_fine_first=int(np.argmax(u))==int(np.argmax(v)),target_vector=t[j].tolist(),source_vector=own[j].tolist(),wrong_vector=other[j].tolist())
            arms[arm]=(identity,null)
            con[f'{f}-{arm}']=dict(own=float(selfsim.mean()),wrong=float(wrong.mean()),gain=float(identity.mean()),rank=float(np.mean(ranks)),correct_fine_first=sum(out[data[k]['case_id']]['same_fine_first'] for k in test),positive=int(sum(identity>0)))
        steady=arms['shape'][0];extra=arms['color'][0]-steady
        null_extra=arms['color'][1]-arms['shape'][1]
        for key,val,null in [('retained',steady,arms['shape'][1]),('additional',extra,null_extra)]:
            low,high=np.quantile(val[boot].mean(1),[.025/4,1-.025/4])
            prob=(1+int((null.mean(1)>=val.mean()-1e-12).sum()))/4000
            con[f'{f}-{key}']=dict(mean=float(val.mean()),positive=int(sum(val>0)),lo=float(low),hi=float(high),p=prob,passes=bool(sufficient and val.mean()>=.05 and low>0 and prob<=.0125))
        sameq=[]
        for j,k in enumerate(test):
            c,s=[actual[a][k] for a in ('color','shape')]
            a,b=[r['measured']['fine'] for r in (c,s)]
            rank=float(centred_direction(rankdata(a))@centred_direction(rankdata(b)))
            sameq.append(rank)
            for r in [c,s]:out[r['case_id']].update(extra=float(extra[j]),cross_request_rank=rank,cross_request_first=int(np.argmax(a))==int(np.argmax(b)))
        con[f'{f}-paired']=dict(cross_request_spearman=float(np.mean(sameq)),same_fine_top=sum(out[actual['color'][k]['case_id']]['cross_request_first'] for k in test))
    for r in records:
        k=r['case_id'];m=matches.get(r['id'])
        r['result']=out.get(k)
        r['status']=r['missing'] or ('进入本问法的配对比较' if r['result'] else '、'.join(m['reasons']))
        r['source_id']=ref[r['id']]['case_id'] if r['id'] in ref else None
    write_lines(D/'case_results.jsonl',records);save(D/'target-fits.json',fits)
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],frames=con,eligible=n,hues=dict(Counter(colour.tolist())),capacity=sufficient,cross_frame_behavior=threshold,
         retained_confirmed=threshold and sufficient and all(con.get(f'{i}-retained',{}).get('passes') for i in (0,1)),
         additional_confirmed=threshold and sufficient and all(con.get(f'{i}-additional',{}).get('passes') for i in (0,1)),new_generation=0))
    print('Families',n,'eligible direct/double frame gate',sufficient,threshold,'measurements',con,flush=True)
