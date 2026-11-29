"""Verify complete vocabularies, calibration, colour masses, and the selected true cache coordinates."""
import base64
from collections import Counter
import json
from pathlib import Path
import numpy as np
from b29_within_layout import D,PARENT,ROOT,SRC,MODES,ARMS,read,rows,save,write_rows
from b29_cache_metrics import summarize
from b29_cache_review import vocab_verify, bf16,logprob,PAGE,LABELS
from real_object_color_material import COLORS

NAMES=LABELS|dict(parent_second='归档三份完整词表',physical='同布局原值恢复',dose='延长布局等幅门',outside='更早前缀原值')
def recheck(cases,capture):
    fields=vocab_verify(cases,capture,D)
    choices=read(SRC/'protocol.json')['analysis']['selection']['choices']
    prior={r['case_id']:r for r in rows(PARENT/'case_results.jsonl')}
    idx={r['case_id']:r for r in cases};ref_cache={};err=0.
    for name in capture['files']:
        with np.load(D/name) as z:
            ids=z['ids'].tolist()
            raw={a:z['native'] if a=='native' else np.bitwise_xor(z['native'],z[a]) for a in MODES}
            for i,k in enumerate(ids):
                ref=prior[k];oldfile=ref['source_file']
                if oldfile not in ref_cache:
                    with np.load(PARENT/oldfile) as gz:
                        base=gz['native']
                        ref_cache[oldfile]={a:base if a=='native' else base^gz[a] for a in ARMS}
                for a,s in idx[k]['parent_full_match'].items():
                    assert s==np.array_equal(raw[a][i],ref_cache[oldfile][a][ref['source_row']])
                for a in MODES:
                    probs=np.exp(logprob(bf16(raw[a][i])))
                    mass=np.array([probs[x].sum() for x in choices])
                    err=max(err,float(np.max(abs(mass-idx[k]['metrics'][a]['colour_mass']))))
    assert err<1e-10;fields['colour_mass_max_error']=err
    return fields

def run():
    q=rows(D/'questions.jsonl');cap=read(D/'capture.json');pilot=read(D/'pilot.json')
    active=rows(D/('case_results.jsonl' if cap['pilot_pass'] else 'pilot-cases.jsonl'))
    idx={r['case_id']:r for r in active};pr=rows(D/'pilot-cases.jsonl');tokens=read(D/'tokens.json')
    check=recheck(active,cap)
    if cap['pilot_pass']:
        check['pilot_independent_cpu']=recheck(pr,cap|dict(files=pilot['files']))
        check['pilot_main_same_full_vocab']=0
        for r in pr:
            main=idx[r['case_id']]
            with np.load(D/r['source_file']) as a,np.load(D/main['source_file']) as b:
                ok=all(np.array_equal(a[m][r['source_row']],b[m][main['source_row']]) for m in MODES)
                check['pilot_main_same_full_vocab']+=int(ok)
    full=[]
    for qq in q:
        k=qq['case_id']
        full.append(idx[k] if k in idx else {a:qq[a] for a in ('case_id','panel','frame','noun','sense','expected','prompt','first','input_ids','span','second')} | dict(eligible=False,checks={},missing=['审查组未过门，按冻结规则停采']))
    write_rows(D/'case_results.jsonl',full)
    panels=summarize(full);gates={k:sum(r['checks'][k] for r in active) for k in active[0]['checks']}
    stats={}
    labels=COLORS
    for name,group in [('all',active),('primary',[r for r in active if r['panel']!='control']),('holdout',[r for r in active if r['panel']=='holdout'])]:
        valid=[r for r in group if r['eligible']]
        if not valid:continue
        sub={}
        for a in ('head_cache','rotate_cache'):
            changes=[(r['case_id'],r['noun'],r['first'],r['metrics']['native']['top'],r['metrics'][a]['top']) for r in valid if r['metrics'][a]['top']!=r['metrics']['native']['top']]
            original=[r['metrics']['native'] for r in valid];edited=[r['metrics'][a] for r in valid]
            sub[a]=dict(top_changes=changes,n=len(valid),ties=sum(m['tied'] for m in edited),punct_delta_mean=float(np.mean([b['punct_mass']-n['punct_mass'] for n,b in zip(original,edited)])),
                        colour_masses_mean_delta=dict(zip(labels,(np.mean([np.subtract(b['colour_mass'],n['colour_mass']) for n,b in zip(original,edited)],axis=0)).tolist(),strict=True)))
        stats[name]=sub
    con=dict(run=cap['run'],cases=len(full),measured=len(active),senses=len({r['sense'] for r in active}),eligible=sum(r['eligible'] for r in active),
             pilot=cap['pilot_pass'],panels=panels,checks=gates,primary_pass=panels['primary']['pass_gate'] and panels['holdout']['pass_gate'],descriptive=stats)
    save(D/'conclusion.json',con);save(D/'validation.json',check)
    view=[];samples=[];summary={}
    with np.load(D/cap['cache']) as z:
        ids=z['ids'].tolist();cache=z['kv']
        assert ids==[r['case_id'] for r in active] and cache.shape==(len(ids),10,3,2,8,128)
        assert z['layers'].tolist()==list(range(30,40)) and z['head128'].shape==(len(ids),2,128)
        selected=[r['case_id'] for r in active if (r['noun'] in ('hill','gravel') and r['frame']==1)
                  or any(r['metrics'][a]['top']!=r['metrics']['native']['top'] for a in ('head_cache','rotate_cache'))] if len(active)>3 else ids[:2]
        for r in full:
            k=r['case_id']
            row={a:r[a] for a in ('case_id','noun','sense','prompt','frame','first','eligible')}
            if k in idx:
                packed=cache[ids.index(k)];v=bf16(packed);assert np.isfinite(v).all()
                summary[k]={a:np.linalg.norm((v[:,i]-v[:,0]).reshape(10,2,-1),axis=-1).tolist() for i,a in [(1,'head'),(2,'rotate')]}
                row.update(missing=[NAMES[n] for n,ok in r['checks'].items() if not ok],metrics=r['metrics'],cache=base64.b64encode(packed.astype('<u2',copy=False).tobytes()).decode('ascii'))
                if k in selected:
                    for l,a,f,g,ch in ((30,0,0,0,5),(34,1,0,2,64),(39,2,1,7,127)):
                        samples.append(dict(case=k,layer=l,arm=a,field=f,group=g,channel=ch,value=float(v[l-30,a,f,g,ch])))
            else:row['missing']=r['missing']
            view.append(row)
    save(D/'cache-summary.json',dict(order='B30–39, K and V residual L2 per arm',cases=summary))
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[r['sense']],measured=r['case_id'] in idx) for r in full])
    save(D/'view-check.json',dict(page=PAGE,samples=samples,cases=len(full)))
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=Path(__file__).with_name('b29_cache_view.html').read_text('utf8').replace('B29/H14 从物名读取后，第二个词怎样变化','同一布局中 B29/H14 的物名读取怎样影响第二个词')
    data=json.dumps(dict(rows=view,tokens=tokens),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (D/PAGE).write_text(template.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    print('verified',con['measured'],con['eligible'],con['primary_pass'],panels['primary'],panels['holdout'],flush=True)

if __name__=='__main__':run()
