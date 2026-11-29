"""Paired family-level main effects and interaction on complete free-form colour answers."""
import shutil
import subprocess
import numpy as np
from unaided_yellow_factorial import ROOT,ENTRY,MODEL,PARENT,LANGS,lines,read,save,write_lines
from unaided_bilingual_score import extract

def contrasts(x):
    # x is family x frame x question language x requested answer language.
    out=x[:,:,:,1]-x[:,:,:,0]
    ask=x[:,:,1,:]-x[:,:,0,:]
    return np.stack([out.mean((1,2)),ask.mean((1,2)),(out[:,:,1]-out[:,:,0]).mean(1)],axis=-1)

def stats(d):
    rng=np.random.default_rng(3201);obs=d.mean(0)
    signs=rng.choice([-1.,1.],size=(19999,len(d)))
    null=signs@d/len(d)
    p=np.array([(1+np.sum(null[:,0]>=obs[0]))/20000,*[(1+np.sum(abs(null[:,j])>=abs(obs[j])))/20000 for j in [1,2]]])
    order=p.argsort();adj=np.empty(3);adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(3,0,-1)))
    boots=rng.integers(0,len(d),size=(10000,len(d)))
    ci=np.quantile(d[boots].mean(1),[.025,.975],axis=0)
    return dict(mean=obs.tolist(),p=p.tolist(),holm=adj.tolist(),lo=ci[0].tolist(),hi=ci[1].tolist(),
        positive=(d>0).sum(0).tolist(),negative=(d<0).sum(0).tolist())

def score(w):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);meta=read(w/'native.json');qs=lines(w/'questions.jsonl');raw=lines(w/'native-answers.jsonl')
    prov=dict(git_sha=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_dirty=bool(subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'status','--short'],cwd=ROOT)),model_path=str(MODEL),model_revision=meta['weights'],seed=3201)
    rows=[]
    for q,a in zip(qs,raw,strict=True):
        assert q['case_id']==a['case_id'];ids=a['generated_ids'];end=ids[-1] in meta['eos'];text=tok.decode(ids[:-1] if end else ids,skip_special_tokens=False)
        assert text==a['output'] and a['eos']==end
        hue,lang,reason=extract(text,end);fmt=lang==q['language']
        rows.append(dict(case_id=q['case_id'],noun=q['noun'],family=q['family_id'],frame=q['frame'],ask=q['ask'],language=q['language'],
            reference=q['expected'],share=max(q['reference']),category=q['category'],output=text,eos=end,generated_ids=ids,first_id=a['first_id'],
            hue=hue,output_language=lang,format_ok=fmt,hit=fmt and hue==q['expected'],yellow=fmt and hue=='yellow',reason=reason,provenance=prov))
    cells=[];both=[];keyed={(r['family'],r['frame'],r['ask'],r['language']):r for r in rows}
    names=sorted({r['family'] for r in rows})
    for f in range(2):
        for ask in LANGS:
            both.append(sum(all(keyed[n,f,ask,l]['hit'] for l in LANGS) for n in names))
            for lang in LANGS:
                group=[keyed[n,f,ask,lang] for n in names];N=len(group);neg=[r for r in group if r['reference']!='yellow'];pos=[r for r in group if r['reference']=='yellow']
                eos=sum(r['eos'] for r in group);fmt=sum(r['format_ok'] for r in group);hit=sum(r['hit'] for r in group)
                cells.append(dict(frame=f,ask=ask,answer=lang,n=N,eos=eos,valid=fmt,hit=hit,
                    non_yellow=len(neg),false_yellow=sum(r['yellow'] for r in neg),any_language_false_yellow=sum(r['hue']=='yellow' for r in neg),
                    valid_negative=sum(r['format_ok'] for r in neg),yellow_ref=len(pos),yellow_recalled=sum(r['hit'] for r in pos),
                    off_language=sum(r['output_language'] not in (None,lang) for r in group),unparsed=sum(r['hue'] is None for r in group),
                    passed=eos/N>=.9 and fmt/N>=.85 and hit/N>=.65))
    neg=[n for n in names if keyed[n,0,LANGS[0],LANGS[0]]['reference']!='yellow']
    x=np.array([[[[int(keyed[n,f,ask,lang]['yellow']) for lang in LANGS] for ask in LANGS] for f in range(2)] for n in neg])
    d=contrasts(x);summary=stats(d);frame_out=(x[:,:,:,1]-x[:,:,:,0]).mean((0,2))
    plan=read(w/'panel.json')
    strat={}
    for label,fams in [('matched',{b for a,b in plan['matched']}),('lower_consensus',{n for n in neg if keyed[n,0,*LANGS]['share']<.8}),
            ('higher_consensus',{n for n in neg if keyed[n,0,*LANGS]['share']>=.8})]:
        indices=[i for i,n in enumerate(neg) if n in fams]
        strat[label]=dict(n=len(indices),mean=d[indices].mean(0).tolist() if indices else None)
    effects=[dict(family=n,noun=keyed[n,0,*LANGS]['noun'],output=v[0],question=v[1],interaction=v[2]) for n,v in zip(neg,d.tolist())]
    old=lines(PARENT/'case_results.jsonl')
    baseline=[dict(frame=f,answer=l,n=sum(r['frame']==f and r['language']==l and r['reference']!='yellow' for r in old),
        false_yellow=sum(r['frame']==f and r['language']==l and r['reference']!='yellow' and r['format_ok'] and r['hue']=='yellow' for r in old)) for f in range(2) for l in LANGS]
    res=dict(run=read(w/'registration.json')['id'],provenance=prov,families=len(names),items=len(rows),cells=cells,both=both,
       effects=summary,frame_out=frame_out.tolist(),strata=strat,discovery_behavior_gate=all(c['passed'] for c in cells) and min(both)/len(names)>=.60,
       meaningful_output=summary['mean'][0]>=.15 and summary['holm'][0]<=.05 and bool((frame_out>0).all()),
       meaningful_question=abs(summary['mean'][1])>=.15 and summary['holm'][1]<=.05,
       meaningful_interaction=abs(summary['mean'][2])>=.15 and summary['holm'][2]<=.05,previous_baseline=baseline,interventions=0)
    write_lines(w/'case_results.jsonl',rows);save(w/'family-effects.json',effects);save(w/'conclusion.json',res)
    roles={'family-effects.json':'evidence','panel.json':'reproducibility','native-answers.jsonl':'evidence'}
    roles.update(dict.fromkeys(meta['files'],'native_field'));roles.update(dict.fromkeys(['preflight.json','history.json','registration.json','native.json'],'reproducibility'))
    for n in ['unaided_yellow_score.py','unaided_bilingual_score.py','unaided_colour_run.py','unaided_colour_memory.py','real_object_color_atlas.py']:
        shutil.copyfile(ENTRY.with_name(n),w/n);roles[n]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='important') for k,v in roles.items()]))
    print('Scored',len(rows),'true generations. Output / question / interaction',summary,'discovery gate',res['discovery_behavior_gate'],flush=True)
