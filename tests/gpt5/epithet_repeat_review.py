"""Use case-keyed native vectors for independent scoring and standalone replay."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from colour_community_fields import bits
from colour_factor_view import pack
from epithet_wording_repeat import OUT,read,save,lines

PAGE='物品原值-3D.html'

def review():
    qs=lines(OUT/'case_results.jsonl');edges=lines(OUT/'pairs.jsonl');qmap={q['case_id']:q for q in qs}
    by={(e['family'],e['genus_index'],e['frame']):e for e in edges}
    with np.load(OUT/'native.npz') as z:
        native=z['a'];ids=z['ids'].tolist()
    assert set(ids)==set(qmap) and len(ids)==1152 and native.shape==(1152,17408)
    raw=bits(native);idx={k:i for i,k in enumerate(ids)}
    def delta(f,g,w):
        a,b=by[f,g,w]['ids'];return raw[idx[b]].astype('f8')-raw[idx[a]]
    families={e['family']:e['stage'] for e in edges}
    train=[];trainpeer=[];y=[]
    for f,phase in families.items():
        if phase!='discovery':continue
        for g in (0,1):
            for w in (2,3):
                train.append(np.mean([delta(f,g,d) for d in (0,1)],axis=0))
                trainpeer.append(np.mean([delta(f,1-g,d) for d in (0,1)],axis=0))
                y.append(delta(f,g,w))
    cal=read(OUT/'fit.json');fit={}
    for n,t in [('own',train),('peer',trainpeer)]:
        x=np.array(t).ravel()
        coef=np.linalg.lstsq(x[:,None],np.array(y).ravel(),rcond=None)[0][0]
        fit[n]=float(np.clip(coef,0,1.5))
        assert abs(fit[n]-cal[n]['coefficient'])<1e-12
    scale=[cal[k]['coefficient'] for k in ('own','peer')]
    held=[e for e in edges if e['is_held']];checks={};max_error=0.;matches=0;pred_by={}
    for e in held:
        f,g,w=e['family'],e['genus_index'],e['frame'];t=delta(f,g,w)
        v0=delta(f,g,0);z0=delta(f,1-g,0)
        v=(v0+delta(f,g,1))*.5;z=(z0+delta(f,1-g,1))*.5
        predictions=dict(own=v,peer=z,own_scaled=v*scale[0],peer_scaled=z*scale[1],own_first=v0,peer_first=z0,zero=np.zeros_like(t),common=(v+z)*.5)
        pred_by[f,g,w]=predictions['own_scaled']
        for n,p in predictions.items():
            s=e['scores'][n];err=t-p;j=int(np.argmax(abs(err)))
            assert j==s['worst'] and abs(t[j]-s['actual'])<1e-12 and abs(p[j]-s['forecast'])<1e-11
            max_error=max(max_error,abs(float(np.linalg.norm(err)/np.sqrt(len(t)))-s['rmse']))
        target=tuple(qmap[k]['first_token_id'] for k in e['ids'])
        words=[tuple(qmap[k]['first_token_id'] for k in by[f,gen,d]['ids']) for gen in (g,1-g) for d in (0,1)]
        strict=all(p==target for p in words);assert strict==e['strict_match'];matches+=strict
    for row in lines(OUT/'interactions.jsonl'):
        f,w=row['family'],row['frame']
        d=(delta(f,1,w)-delta(f,0,w))-(pred_by[f,1,w]-pred_by[f,0,w])
        max_error=max(max_error,abs(np.linalg.norm(d)/np.sqrt(len(d))-row['scores']['own_scaled']['rmse']))
    assert max_error<1e-10 and len(held)==192
    res=read(OUT/'conclusion.json')
    for k in ('all','strict','donors_match','change','both_correct'):
        mask={'all':lambda e:True,'strict':lambda e:e['strict_match'],'donors_match':lambda e:e['donors_match'],'change':lambda e:e['changes'],'both_correct':lambda e:all(e['correct'])}[k]
        rows=[e for e in held if mask(e)]; fam=sorted({e['family'] for e in rows})
        assert len(rows)==res['groups'][k]['n'] and len(fam)==res['groups'][k]['families']
        arr=[np.mean([e['scores']['own_scaled']['rmse'] for e in rows if e['family']==f]) for f in fam]
        if arr:assert abs(np.mean(arr)-res['groups'][k]['methods']['own_scaled']['rmse'])<1e-12
    save(OUT/'validation.json',dict(cases=len(qs),held=len(held),strict_matches=matches,independent_slopes=fit,maximum_rmse_error=float(max_error),
         checked_interactions=len(pred_by)//2,raw_units=17408))
    def mkprobe(e):
        f,g,w=e['family'],e['genus_index'],e['frame'];j=e['scores']['own_scaled']['worst'] if e['is_held'] else 17
        endpoints=lambda g,w:[float(raw[idx[k],j]) for k in by[f,g,w]['ids']]
        s=e.get('scores',{})
        return dict(pair=e['id'],case=e['ids'][1],name=e['names'][1],unit=j,values=endpoints(g,w),
            own=[endpoints(g,d) for d in (0,1)],peer=[endpoints(1-g,d) for d in (0,1)],pred={k:float(a['forecast']) for k,a in s.items() if a['worst']==j},
            token=[qmap[k]['input_token'] for k in e['ids']],position=[qmap[k]['position'] for k in e['ids']],output=e['outputs'],strict=e['strict_match'])
    extreme=max(held,key=lambda e:abs(e['scores']['own_scaled']['actual']-e['scores']['own_scaled']['forecast']))
    opposite=min(held,key=lambda e:e['scores']['peer_scaled']['rmse']-e['scores']['own_scaled']['rmse'])
    donor=next(e for e in edges if e['stage']=='confirm' and e['frame']==0)
    probes=[mkprobe(e) for e in (extreme,opposite,donor)]
    fields={k:pack(native[i].astype('<u2').tobytes()) for i,k in enumerate(ids)}
    tiny=[]
    for e in edges:
        f,g=e['family'],e['genus_index'];own=[by[f,g,d]['ids'] for d in (0,1)];peer=[by[f,1-g,d]['ids'] for d in (0,1)]
        tiny.append({k:e[k] for k in ('id','ids','names','stage','frame','is_held','strict_match')}|dict(own=own,peer=peer))
    records={k:{field:q[field] for field in ('noun','prompt','position','input_token','input_ids','e_positions','g_positions','first_token_id','output','grade','expected','missing_forecast')} for k,q in qmap.items()}
    js=lambda v:json.dumps(v,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    template=Path(__file__).with_name('epithet_repeat_view.html').read_text('utf8')
    base=Path(__file__).with_name('epithet_pair_view.html').read_text('utf8')
    previous=Path(__file__).with_name('colour_factor_view.html').read_text('utf8')
    css=previous[previous.index('<style>')+7:previous.index('</style>')]
    events=base[base.index('plot.onpointerdown'):base.index("el('query').value=decodeURIComponent")]
    html=template.replace('/*STYLE*/',css).replace('/*EVENTS*/',events)
    (OUT/PAGE).write_text(html.replace('/*ROWS*/',js(tiny)).replace('/*QS*/',js(records)).replace('/*NATIVE*/',js(fields)).replace('/*SCALE*/',js(scale)),encoding='utf8')
    save(OUT/'lookup.json',[dict(id=k,name=q['noun'],aliases=[],measured=True) for k,q in qmap.items()])
    save(OUT/'view-check.json',dict(cases=len(qs),pairs=len(edges),probes=probes,scale=scale));print('Verified',len(held),'full-width held contrasts',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):review()
