"""Paired item-by-attribute colour contrasts and within-shape negative controls."""
import numpy as np
from collections import defaultdict
from unaided_attribute_request import D,COLORS,file_sha,lines,read,save,write_lines

def assess():
    qs=lines(D/'questions.jsonl');raw=lines(D/'native-answers.jsonl');cases=[];prefixes={};pairs=defaultdict(dict)
    native=read(D/'native.json');assert native['exact']
    ids=[]
    for n,h in native['files'].items():
        assert file_sha(D/n)==h
        with np.load(D/n,allow_pickle=False) as z:
            for j,k in enumerate(z['ids'].tolist()):
                ids.append(k);prefixes[k]=tuple(z[field][j,:3].tobytes() for field in ['after20','after39'])
    assert ids==[r['case_id'] for r in qs]==[r['case_id'] for r in raw]
    prefix_equals=[]
    for q,r in zip(qs,raw,strict=True):
        row=dict(r,attribute=q['attribute'],pair=q['pair'],object_id=q['id'],other=q['other'],target_colour=q['expected'],
                 correct=r['correct'] if q['attribute']=='color' else None)
        scores=np.asarray(r['scores'],float);a=COLORS.index(q['expected']);b=COLORS.index(q['other'])
        centered=scores-scores.mean()
        row['margin']=float(scores[a]-scores[b])
        row['normalized_margin']=float(row['margin']/max(1.e-15,np.linalg.norm(centered)))
        row['color_word']=bool(r['eos'] and r['word'] in COLORS)
        row['missing_causal']='无 · 未进行参数或原生激活干预。'
        cases.append(row);pairs[q['pair'],q['frame']][q['id'],q['attribute']]=row
    pstats=[]
    for (pair,frame),g in sorted(pairs.items()):
        objs=sorted({x[0] for x in g});assert len(objs)==2 and len(g)==4
        for o in objs:
            u,v=[g[o,mode]['case_id'] for mode in ('color','shape')]
            prefix_equals.append(prefixes[u]==prefixes[v])
        per=dict(pair=pair,frame=frame,names=[g[o,'color']['noun'] for o in objs],
                 expected=[g[o,'color']['expected'] for o in objs],ids={mode:[g[o,mode]['case_id'] for o in objs] for mode in ('color','shape')})
        for m in ('margin','normalized_margin'):
            for mode in ('color','shape'):
                per[mode+'_'+m]=sum(g[o,mode][m] for o in objs)/2
            per[m]=per['color_'+m]-per['shape_'+m]
        pstats.append(per)
    groups=sorted(set(r['pair'] for r in pstats));n=len(groups);rng=np.random.default_rng(3194);ix=rng.integers(n,size=(10000,n))
    boundaries={};hundred={}
    for m in ('margin','normalized_margin'):
        ds=np.array([[next(x[m] for x in pstats if x['pair']==g and x['frame']==f) for g in groups] for f in (0,1)])
        boundaries[m]=float(np.quantile(ds[:,ix].mean(2).min(0),.05))
        hundred[m]=[dict(mean=float(v.mean()),positive=int((v>0).sum()),zero=int((v==0).sum())) for v in ds]
    behavior=[]
    for f in (0,1):
        a=[r for r in cases if r['frame']==f and r['attribute']=='color'];b=[r for r in cases if r['frame']==f and r['attribute']=='shape']
        behavior.append(dict(n=len(a),correct=sum(r['correct'] for r in a),color_word=sum(r['color_word'] for r in a),
            shape_noncolor=sum(r['eos'] and bool(r['output'].strip()) and not r['color_word'] for r in b),
            both_objects_color_correct=sum(all(next(r for r in a if r['case_id']==i)['correct'] for i in row['ids']['color']) for row in pstats if row['frame']==f)))
    beh=all(v['correct']/v['n']>=.65 and v['color_word']/v['n']>=.85 and v['shape_noncolor']/v['n']>=.75 for v in behavior)
    good=beh and n>=24 and all(prefix_equals) and boundaries['margin']>0 and all(v['mean']>=.25 and v['positive']/n>=.6 for v in hundred['margin'])
    result=dict(run=read(D/'registration.json')['id'],pairs=n,prompts=len(cases),behavior=behavior,behavior_pass=beh,
                equivalent_prefix=sum(prefix_equals),prefix_count=len(prefix_equals),contrast=hundred,simultaneous_lower=boundaries,
                technical=all(prefix_equals),passed=good)
    write_lines(D/'case_results.jsonl',cases);save(D/'pair-results.json',pstats);save(D/'conclusion.json',result);print(result,flush=True)

if __name__=='__main__':assess()
