"""Link condition-hidden single-reader classifications with original arms after review."""
from p4761_score import *
def judges(labels):
    tasks=read(R/'snippets.json');key=read(R/'lookup.json')
    assert len(labels)==len(tasks)==N
    codes={k:np.full((N,len(free)),'?')for k in MODELS}
    hidden=[]
    for a,b in zip(tasks,labels):
        d=key[str(a['j'])];idx=d['idx']
        assert len(a['candidates'])==len(b) and set(b)<=set('SWGUO'),a
        for k,v in d['arms'].items():
            codes[k][idx]=[b[t]for t in v]
        hidden.append(dict(**a,labels=b))
    write(R/'rated.json',hidden)
    return codes
def rescue(c,fam):
    good=[i for i in fam if (c[2*i:2*i+2,0]=='S').all()]
    sub=np.array([a for f in good for a in (2*f,2*f+1)],int)
    dam=sub[c[sub,1]=='W'];safe=sub[c[sub,1]!='W']
    out=dict(strong=good,damage=dam.tolist(),damagedWords=len(set(dam//2)),passages={},arms={})
    for j,name in enumerate(names):
        got=dam[c[dam,j]=='S'];bad=safe[c[safe,j]=='W'];other=safe[(c[safe,j]!='S')&(c[safe,1]=='S')]
        out['arms'][name]=dict(rescued=got.tolist(),newWrong=bad.tolist(),lostS=other.tolist(),
          strongS=int((c[sub,j]=='S').sum()),allCounts={a:int((c[[v for i in fam for v in (2*i,2*i+1)],j]==a).sum())for a in 'SWGUO'})
        out['passages'][name]=bool(out['damagedWords']>=3 and len(got)*2>=len(dam) and not len(bad))
    score=lambda n:len(out['arms'][n]['rescued'])
    out['passages']['synSpecific']=out['passages']['syn']and score('syn')>max(score('foil'),score('random'))
    return out
def review(labels):
    codes=judges(labels);summ={};audit=read(R/'audit.json');score=read(R/'score.json')
    import json
    with (R/'case_results.jsonl').open('w',encoding='utf8')as fp:
        for k,c in codes.items():
            assert not (c=='?').any()
            f,lp,m,first=arrays(k);v,g,y,eu=effects(k);texts=fragments(k)
            d=summ[k]={};doc=read(R/f'{k}.json')
            for tag,fam in [('new',range(32)),('old',range(32,48))]:
                z=d[tag]=rescue(c,fam)
                z['qualified']=section(k,z['strong'])
                z['pair_clean']=int((m[0].reshape(-1,2)[list(fam)]>0).all(1).sum())
                z['all']=score[k][tag]
            d['matched']=section(k,audit[k]['same_length'])
            d['codes']=c.tolist()
            spans=read(R/k/'free.json')['tokens']
            for i,r in enumerate(rows()):
                record=dict(model=k,group='new'if i<64 else'old',prompt=r,ids=doc['rows'][i],
                 candidate={a:dict(total=lp[j,i].sum(-1).tolist(),margin=float(m[j,i]),first=float(first[j,i])) for j,a in enumerate(A)},
                 greedy={a:dict(tokens=spans[j*N+i],text=texts[i][j],code=c[i,j])for j,a in enumerate(names)},
                 functional=dict(slope=g[i].tolist(),full=y[i].tolist(),euclid=eu[i].tolist(),G=np.outer(g[i],g[i]).tolist()),
                 contrasts={a:float(b[i])for a,b in v.items()})
                fp.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
            print(k,[(tag,len(d[tag]['strong']),d[tag]['damage'])for tag in ('new','old')])
    write(R/'conclusion.json',dict(phase=4761,mode='offline',seed=4761,arms=A,greedy=names,labels='single masked assistant review',models=summ))
