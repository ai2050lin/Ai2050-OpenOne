"""Shared score packaging and risk ranking, no access to new outcomes."""
import csv
from p4465_predict import np,D,r,j,read,need,ARMS,METHODS,SCALES,HUES,save,file_sha,digest,src
def package(y,ids):
    import torch
    top,who=y.topk(2,1)
    return torch.cat([who,top,y[:,ids]],1).cpu().numpy()
def unpack(y,q):
    raw=y[:,4:].astype(float)
    mapper={v:i for i,t in enumerate(q['design']['choices']) for v in t}
    groups=np.cumsum([len(g) for g in q['design']['choices']])
    need(raw.shape[1]==groups[-1],'hues')
    cls=np.array([mapper.get(int(x[0]),-1) if x[2]>x[3] else -1 for x in y])
    v=np.stack([z.max(1) for z in np.split(raw,groups[:-1],axis=1)],axis=1)
    return cls,v
def baseline(q):
    with (r.D/'cases.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    need([x['case_id'] for x in rows]==[x['case_id'] for x in q['cases']],'order')
    return np.array([x['match']=='True' and x['first_match']=='True' for x in rows])
def risk(y,ref,q):
    # Negative signed confidence of the native correct answer in the forecast.
    cls,v=unpack(y,q)
    gap=y[:,2]-y[:,3]
    return np.where(cls==ref,-gap,y[:,2]-v[np.arange(len(v)),ref])
def ranking(eligible,loss):
    # Within a tie use only a fixed hash independent of the response.
    available=np.flatnonzero(eligible)
    def order(indices,vals):
        return sorted(indices,key=lambda i:(-float(vals[i]),digest([4465,int(i)])))
    items=order(available,loss)
    groups=np.unique(available//16)
    severity=np.where(eligible,loss,-np.inf).reshape(-1,16).max(1)
    species=order(groups,severity)
    return dict(rows=[int(i) for i in items[:(len(items)+9)//10]],
                species=[int(i) for i in species[:(len(species)+9)//10]])
def subsets(q,s):
    n=np.arange(2048)
    return dict(main=n>=256,held=np.isin(n,s['held']),
        NP=(n>=256)&np.array([x['order']=='NP' for x in q['cases']]),
        PN=(n>=256)&np.array([x['order']=='PN' for x in q['cases']]),
        common=(n>=256)&np.array([x['name']=='common' for x in q['cases']]),
        scientific=(n>=256)&np.array([x['name']=='scientific' for x in q['cases']]))
def score(q,s,first):
    with np.load(D/'prediction.npz') as f:pred=dict(f)
    items=q['cases']
    ref=np.array([x['gold'] for x in items])
    eligible=baseline(q)
    base=unpack(pred['base'],q)[0]
    need((base[eligible]==ref[eligible]).all() and eligible[256:].sum()==740,'support')
    table=[dict(case_id=x['case_id'],family=x['family'],symbol=x['symbol'],noun=x['noun'],field=x['field'],order=x['order'],
           stage=x['stage'],strict=bool(ok)) for x,ok in zip(items,eligible,strict=True)]
    risks={};groups=[]
    subset=subsets(q,s)
    for key,y in pred.items():
        if key.startswith('old'):continue
        vals=risk(y,ref,q)
        cls=unpack(y,q)[0]
        risks[key]={}
        for i,t in enumerate(table):
            t[key+'_hue']=HUES[cls[i]] if cls[i]>=0 else 'other'
            t[key+'_risk']=float(vals[i]) if eligible[i] else None
        for group,m in subset.items():
            flag=m&eligible
            rank=ranking(flag,vals)
            risks[key][group]=rank
            groups.append(dict(key=key,subset=group,eligible=int(flag.sum()),projected_lost=int(((cls!=ref)&flag).sum()),
                worst_case=items[rank['rows'][0]]['case_id'],worst_species=items[rank['species'][0]*16]['symbol']))
    if first:save(D/'risk.json',risks)
    need(risks==read(D/'risk.json'),'rank')
    stats=read(D/'diagnostics.json')
    report=dict(prediction=file_sha(D/'prediction.npz'),risk=file_sha(D/'risk.json'),eligible=int(eligible[256:].sum()),
               held=len(s['held']),held_eligible=int(eligible[s['held']].sum()),checks=len(stats),
               adjoint=max(max(i['adjoint']) for i in stats),relative=max(i['rel'] for i in stats))
    return report,table,groups
