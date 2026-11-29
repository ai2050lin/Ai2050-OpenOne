"""Recompute signed interventions, dose gates, complete vocabularies and raw 3D coordinates."""
import base64
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
from colon_reread import D,PARENT,ROOT,ARMS,read,rows,save,file_sha
from b29_cache_review import bf16,logprob,PAGE

def panels(cases):
    out={}
    for group in ('discovery','holdout'):
        allrows=[r for r in cases if r['split']==group];rr=[r for r in allrows if r['eligible']]
        d=dict(n=len(allrows),eligible=len(rr),families=len({r['family'] for r in rr}),passed=False)
        if rr:
            assert d['families']==len(rr)
            def take(a,k):return np.array([r['metrics'][a][k] for r in rr])
            e=take('rotated','margin')-take('noun','margin');raw=take('native','margin')-take('noun','margin');p=np.random.default_rng(3252).integers(0,len(rr),size=(50000,len(rr)))
            intervals=np.quantile(np.stack([e[p].mean(1),raw[p].mean(1)]),[.01/8,1-.01/8],axis=1)
            d.update(mean=float(e.mean()),median=float(np.median(e)),raw_mean=float(raw.mean()),positive=int((e>0).sum()),
                     raw_positive=int((raw>0).sum()),net_ci=intervals[:,0].tolist(),raw_ci=intervals[:,1].tolist(),
                     passed=bool(len(rr)>=max(24,.8*len(allrows)) and np.min(intervals[0])>0 and np.median(e)>0 and (e>0).mean()>.5),
                     observed={})
            target=[r['target'] for r in rr];rival=[r['rival'] for r in rr]
            for a in ARMS:
                old=take('native','actual_class');new=take(a,'actual_class');mass=take(a,'colour_mass')
                d['observed'][a]=dict(mean_margin=float(take(a,'margin').mean()),mean_kl=float(take(a,'kl').mean()),
                    changed=int(np.sum(take(a,'top')!=take('native','top'))),ties=int(take(a,'tied').sum()),colour_to_colour=int(np.sum((old!=new)&~np.isin(old,['other','punct'])&~np.isin(new,['other','punct']))),
                    colour_to_other=int(np.sum(~np.isin(old,['other','punct'])&np.isin(new,['other','punct']))),
                    colour_mass=float(mass.sum(1).mean()),punct_mass=float(take(a,'punct_mass').mean()),
                    target_mass=float(mass[np.arange(len(rr)),target].mean()),rival_mass=float(mass[np.arange(len(rr)),rival].mean()))
            examples=sorted(zip(e,rr),key=lambda z:z[0]);d['extremes']=[(r['case_id'],float(v)) for v,r in [examples[0],examples[-1]]]
        out[group]=d
    return out

def recheck(rr,choices):
    by=defaultdict(list)
    for r in rr:by[r['fields'],r['vocab']].append(r)
    parent={};mass_by={};samples={};errs=[];maxerr=0.;matched_ctx=0;ratios=[]
    for (fields,vocab),records in by.items():
        with np.load(D/fields) as f,np.load(D/vocab) as z:
            ids=f['ids'].tolist();assert ids==z['ids'].tolist()
            mass=f['mass'];dose=f['dose'];write=f['write'];prefix=f['prefix'];err=f['errors']
            assert mass.shape==(len(ids),40,2,40) and write.shape==(len(ids),40,2,5120) and np.isfinite(write).all()
            norms=np.sqrt(np.einsum('blac,blac->bla',write,write,dtype=np.float64))
            assert np.allclose(norms,dose[:,:,:2],atol=1e-4,rtol=1e-4)
            base=z['native'];raw={a:base if a=='native' else np.bitwise_xor(base,z[a]) for a in ARMS}
            for r in records:
                k=r['case_id'];i=r['row'];assert k==ids[i]
                mass_by[k]=base64.b64encode(mass[i].astype('<f4',copy=False).tobytes()).decode()
                samples[k]=dict(h=float(mass[i,23,0,17]),context=float(mass[i,23,1,17]),delta=float(write[i,23,0,567]),rotation=float(write[i,23,1,567]))
                ref=r['second_field']
                if ref['file'] not in parent:
                    with np.load(PARENT/ref['file']) as q:parent[ref['file']]=(q['ids'].tolist(),q['logits'].copy())
                keys,orig=parent[ref['file']]
                assert keys[ref['row']]==k and r['checks']['parent']==np.array_equal(base[i],orig[ref['row']])
                assert r['checks']['restore']==np.array_equal(base[i],raw['restore'][i])
                assert r['checks']['prefix']==bool(prefix[i].all()) and r['checks']['mask']==bool(err[i].max()<=2e-5)
                assert np.array_equal(dose[i],r['doses']) and float(err[i].max())==r['max_mask_error']
                s=dose[i].astype(float);dn=s[:,0];rc=np.linalg.norm(s[:,1])/np.linalg.norm(dn)
                matched=np.where(dn>=.01,np.abs(s[:,1]-dn)<=dn*.1,np.abs(s[:,1]-dn)<=.01)
                assert r['checks']['dose']==bool(matched.all() and np.linalg.norm(dn)>=.01 and .9<=rc<=1.1)
                ratios.append(rc);matched_ctx+=int(np.all(np.where(dn>=.01,np.abs(s[:,2]-dn)<=.1*dn,np.abs(s[:,2]-dn)<=.01)))
                lp0=logprob(bf16(base[i]))
                for a in ARMS:
                    t=bf16(raw[a][i]).astype(float);lp=logprob(t);m=r['metrics'][a]
                    scores=[np.logaddexp.reduce(t[ix]) for ix in choices]
                    top=int(t.argmax());v=float(t[top]);t[top]=-np.inf;j=int(t.argmax())
                    assert [top,v,j,float(t[j])]==[m['top'],m['winner'],m['runner'],m['runner_logit']]
                    maxerr=max(maxerr,abs(m['margin']-(scores[r['target']]-scores[r['rival']])),abs(m['kl']-np.exp(lp0)@(lp0-lp)))
                errs.append(r['max_mask_error'])
    assert maxerr<1e-9
    return dict(vocab_rows=len(rr)*len(ARMS),dose_coords=len(rr)*40*2*5120,maximum_error=maxerr,max_mask_error=max(errs),
                matched_context_layers_all=matched_ctx,dose_ratio_range=[min(ratios),max(ratios)]),mass_by,samples

def review():
    cap=read(D/'capture.json');full=rows(D/'case_results.jsonl');active=[r for r in full if r['metrics']]
    validation,masses,samples=recheck(active,cap['choices'])
    if cap['pilot_pass']:
        pr=rows(D/'pilot-cases.jsonl');validation['pilot']=recheck(pr,cap['choices'])[0]
        validation['pilot_main_exact']=0;by={r['case_id']:r for r in active}
        for q in pr:
            r=by[q['case_id']]
            with np.load(D/q['vocab']) as a,np.load(D/r['vocab']) as b:
                validation['pilot_main_exact']+=int(all(np.array_equal(a[m][q['row']],b[m][r['row']]) for m in ARMS))
    p=panels(full);check={s:sum(r['checks'][s] for r in active) for s in active[0]['checks']}
    con=dict(run=cap['run'],measured=len(active),planned=len(full),eligible=sum(r['eligible'] for r in active),checks=check,panels=p,
             pass_gate=all(v['passed'] for v in p.values()),pilot=cap['pilot_pass'])
    chosen=[]
    for group in ('holdout','discovery'):
        for k,_ in p[group].get('extremes',[]):
            if k not in chosen:chosen.append(k)
    if not chosen:chosen=[r['case_id'] for r in active[:2]]
    for r in active:
        if r['metrics']['noun']['actual_class']!=r['metrics']['native']['actual_class'] and r['case_id'] not in chosen:
            chosen.append(r['case_id']);break
    view=[]
    for r in full:
        v={k:r[k] for k in ('case_id','sense','noun','prompt','target_colour','rival_colour','donor_name','eligible','metrics','missing')}
        v['bad']=[k for k,b in r['checks'].items() if not b]
        if r['metrics']:v.update(fields=r['fields'],row=r['row'],mass=masses[r['case_id']],doses=r['doses'])
        view.append(v)
    save(D/'conclusion.json',con);save(D/'validation.json',validation)
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[r['sense']],measured=bool(r['metrics'])) for r in full])
    save(D/'view-check.json',dict(page=PAGE,n=len(full),samples={k:samples[k] for k in chosen}))
    hashes={r['fields']:None for r in active};hashes={k:file_sha(D/k) for k in hashes}
    libs=ROOT/'frontend/node_modules';plot=libs/'plotly.js/dist/plotly-gl3d.min.js';zipjs=libs/'fflate/umd/index.js'
    tpl=Path(__file__).with_name('colon_reread_view.html').read_text('utf8')
    db=json.dumps(dict(rows=view,hashes=hashes),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    page=tpl.replace('/*PLOT*/',plot.read_text('utf8')).replace('/*ZIP*/',zipjs.read_text('utf8')).replace('__DATA__',db)
    for license in (plot.with_suffix('.js.LICENSE.txt'),libs/'fflate/LICENSE'):page+='<template>'+license.read_text('utf8').replace('<','&lt;')+'</template>'
    (D/PAGE).write_text(page,encoding='utf8');print(con['planned'],con['measured'],con['checks'],{k:[z['n'],z['eligible'],z.get('mean'),z.get('net_ci'),z['passed']] for k,z in p.items()},flush=True)
if __name__=='__main__':review()
