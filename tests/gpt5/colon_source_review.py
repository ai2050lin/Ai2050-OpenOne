"""Independent CPU readback of signed source effects, calibration and raw coordinates."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from colon_source_dose import D, PARENT, ROOT, ARMS, read, rows, save, file_sha
from b29_cache_review import PAGE, bf16, logprob
from b29_within_layout import D as CACHE
from neutral_colon_score import outcome, CATEGORIES

def verify(records, cap):
    choices=cap['choices'];punct=read(CACHE/'capture.json')['punctuation_ids']
    by=defaultdict(list);refs={};samples={};worst=0.;coords=0;oldmetrics=0
    prev={r['case_id']:r for r in rows(PARENT/'case_results.jsonl')}
    for r in records:by[r['fields'],r['vocab']].append(r)
    for (ff,vv),rr in by.items():
        with np.load(D/ff) as f,np.load(D/vv) as z:
            ids=f['ids'].tolist();assert ids==z['ids'].tolist()
            w=f['write'];st=f['stats'];flags=f['flags'];coords+=w.size
            assert w.shape==(len(ids),40,6,5120) and np.isfinite(w).all()
            norm=np.sqrt(np.einsum('blac,blac->bla',w,w,dtype=np.float64))
            cos=np.einsum('blac,blac->bla',w[:,:,:3],w[:,:,3:],dtype=np.float64)/np.maximum(norm[:,:,:3]*norm[:,:,3:],1e-20)
            assert np.allclose(norm[:,:,:3],st[:,:,0],atol=1e-5,rtol=1e-5) and np.allclose(norm[:,:,3:],st[:,:,1],atol=1e-5,rtol=1e-5)
            assert np.allclose(cos,st[:,:,2],atol=2e-5)
            base=z['native'];raw={a:base if a=='native' else base^z[a] for a in ARMS}
            for r in rr:
                i=r['row'];k=r['case_id'];j=r['parent_index']['row'];name=r['parent_index']['vocab']
                if name not in refs:
                    with np.load(PARENT/name) as x:refs[name]={a:x[a] for a in ('ids','native','noun','context','rotated','restore')}
                parent=refs[name];old=prev[k];ch=r['checks'];assert ids[i]==parent['ids'][j]==k
                assert ch['parent']==np.array_equal(base[i],parent['native'][j]) and np.array_equal(base[i],raw['restore'][i])
                tau=np.array(r['tau']);oldnorm=np.array(old['doses'])
                assert np.array_equal(tau,.5*np.minimum(oldnorm[:,0],oldnorm[:,2]))
                actual=st[i,:,0].astype(float);available=st[i,:,1].astype(float);active=tau>=.01
                tol=np.where(active,.1*tau,.01);den=np.linalg.norm(tau)
                close=np.all(abs(actual-tau[:,None])<=tol[:,None]) and np.all(np.ptp(actual,axis=1)<=np.where(active,actual.min(1)*.10,.01))
                assert ch['matched']==bool(close and den>0 and np.all(abs(np.linalg.norm(actual,axis=0)/den-1)<=.10))
                assert ch['support']==bool(sum(tau>=.05)>=24 and den>=1)
                assert ch['alignment']==bool(np.all(cos[i,active]>=.95)) and ch['within']==bool(np.all(actual<=available+2e-5))
                assert ch['mask']==bool(flags[i,:,1].max()<=2e-5) and ch['prefix']==bool(flags[i,:,0].all())
                assert ch['restore']==bool(not flags[i,:,2].any()) and r['eligible']==all(ch.values())
                first_lp=logprob(bf16(base[i]))
                for source,metrics in [(raw,r['metrics']),(parent,old['metrics'])]:
                    for a in ARMS:
                        v=(source[a][i] if source is raw else (parent['native'][j] if a=='native' else parent[a][j]^parent['native'][j]))
                        v=bf16(v).astype(float);lp=logprob(v);top=int(v.argmax());win=v[top];v[top]=-np.inf;second=int(v.argmax());m=metrics[a]
                        assert [top,win,second,v[second]]==[m['top'],m['winner'],m['runner'],m['runner_logit']]
                        scores=np.array([np.logaddexp.reduce(lp[g]) for g in choices]);prob=np.exp(lp)
                        assert m['actual_class']==CATEGORIES[outcome(top,m['word'],choices)]
                        worst=max(worst,abs(m['margin']-(scores[r['target']]-scores[r['rival']])),abs(m['kl']-np.exp(first_lp)@(first_lp-lp)),
                                  abs(m['punct_mass']-prob[punct].sum()),float(np.max(abs(np.exp(scores)-m['colour_mass']))))
                    if source is parent:oldmetrics+=len(ARMS)
                samples[k]=dict(raw=w[i,23,:,567].tolist(),cos=cos[i,23].tolist(),tau=tau[23])
    assert worst<1e-8
    return dict(rows=len(records),coords=coords,complete_vocab=len(records)*len(ARMS),parent_fullmask_vocab=oldmetrics,max_error=worst),samples

def panels(full, allowed):
    out={}
    for split in ('discovery','holdout'):
        group=[r for r in full if r['split']==split];measured=[r for r in group if r['metrics']]
        valid=[r for r in measured if r['eligible']]
        d=dict(planned=len(group),measured=len(measured),valid=len(valid),inference=False,passed=False)
        out[split]=d
        if not allowed or len(valid)<max(.8*len(group),24):continue
        assert len({r['family'] for r in valid})==len(valid)
        m={a:np.array([r['metrics'][a]['margin'] for r in valid]) for a in ARMS}
        e=m['context']-m['noun'];rn=m['native']-m['noun'];rc=m['native']-m['context']
        idx=np.random.default_rng(3253).integers(len(valid),size=(50000,len(valid)))
        ci=np.quantile([v[idx].mean(1) for v in (e,rn)],[.01/8,1-.01/8],axis=1)
        strength=max(np.median(abs(rn)),np.median(abs(rc)))
        d.update(inference=True,mean=e.mean(),median=np.median(e),positive=int(sum(e>0)),raw=rn.mean(),context=rc.mean(),rotation=(m['rotated']-m['noun']).mean(),
                 ci_e=ci[:,0].tolist(),ci_raw=ci[:,1].tolist(),strength=float(strength),passed=bool((ci[0]>0).all() and np.median(e)>0 and (e>0).mean()>.5 and strength>=.1),actual={})
        for a in ARMS:
            pairs=[(r['metrics']['native'],r['metrics'][a]) for r in valid]
            def basic(v):return v['actual_class'] not in ('punct','other')
            d['actual'][a]=dict(changed=sum(x['top']!=y['top'] for x,y in pairs),colour_to_colour=sum(basic(x) and basic(y) and x['actual_class']!=y['actual_class'] for x,y in pairs),
                colour_to_other=sum(basic(x) and not basic(y) for x,y in pairs),spaces=sum(not y['word'].strip() for _,y in pairs),punct=sum(y['actual_class']=='punct' for _,y in pairs),
                mean_kl=np.mean([y['kl'] for _,y in pairs]),ties=sum(y['tied'] for _,y in pairs))
    return out

def review():
    full=rows(D/'case_results.jsonl');cap=read(D/'capture.json');active=[r for r in full if r['metrics']]
    val,samples=verify(active,cap)
    if cap['pilot_pass']:
        pilot=rows(D/'pilot-cases.jsonl');val['pilot']=verify(pilot,cap)[0]
        index={r['case_id']:r for r in active}
        for a in pilot:
            b=index[a['case_id']]
            with np.load(D/a['vocab']) as z,np.load(D/b['vocab']) as zz:
                assert all(np.array_equal(z[arm][a['row']],zz[arm][b['row']]) for arm in ARMS)
    p=panels(full,cap['pilot_pass']);counts=Counter(k for r in active for k,good in r['checks'].items() if good)
    con=dict(run=cap['run'],pilot=cap['pilot_pass'],planned=len(full),measured=len(active),checks=dict(counts),panels=p,pass_gate=all(z['passed'] for z in p.values()))
    save(D/'conclusion.json',con);save(D/'validation.json',val)
    choices=set(read(D/'frame.json')['pilot']);key=lambda r:r['metrics']['context']['margin']-r['metrics']['noun']['margin']
    for split in ('discovery','holdout'):
        rr=[r for r in active if r['split']==split]
        if rr:choices.update([min(rr,key=key)['case_id'],max(rr,key=key)['case_id']])
    missing=next((r['case_id'] for r in full if not r['metrics']),None)
    save(D/'view-check.json',dict(page=PAGE,samples={k:samples[k] for k in sorted(choices)},missing=missing))
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[r['sense']],measured=bool(r['metrics'])) for r in full])
    view=[]
    for r in full:
        rec={k:r[k] for k in ('case_id','sense','noun','prompt','first','target_colour','rival_colour','eligible','metrics','checks','missing','tau')}
        if r['metrics']:rec.update({k:r[k] for k in ('doses','cos','failed_layers','fields','row')})
        view.append(rec)
    libs=ROOT/'frontend/node_modules';plot=libs/'plotly.js/dist/plotly-gl3d.min.js'
    page=Path(__file__).with_name('colon_source_view.html').read_text('utf8').replace('/*PLOT*/',plot.read_text('utf8')).replace('/*ZIP*/',(libs/'fflate/umd/index.js').read_text('utf8'))
    db=dict(rows=view,hashes={n:file_sha(D/n) for n in set(r['fields'] for r in active)},labels=cap['axes'])
    page=page.replace('__DATA__',json.dumps(db,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    for license in (plot.with_suffix('.js.LICENSE.txt'),libs/'fflate/LICENSE'):page+='<template>'+license.read_text('utf8').replace('<','&lt;')+'</template>'
    (D/PAGE).write_text(page,'utf8')
    print('checked',val,con,flush=True)

if __name__=='__main__':review()
