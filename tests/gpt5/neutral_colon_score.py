"""Prespecified split, identity-side forecasts, comparators and family-level inference."""
from collections import Counter,defaultdict
import string
import numpy as np
from neutral_colon_second import COLORS,order
CATEGORIES=COLORS+['punct','other']
METHODS=('frame','category','matched','identity')

def outcome(tid,word,choices):
    for i,ids in enumerate(choices):
        if tid in ids:return i
    s=word.strip()
    return 11 if s and all(ch in string.punctuation for ch in s) else 12

def predict(r,train):
    flat=np.ones(13)
    for t in train:flat[t['actual_class']]+=1
    flat/=flat.sum();cat=12*flat
    for t in train:
        if r['category']==t['category']:cat[t['actual_class']]+=1
    cat/=cat.sum()
    def dist(source):
        a=np.array(source['other_scores']);s=np.exp(a-a.max());s/=s.sum()
        return np.r_[s*cat[:11].sum(),cat[11:]]
    matched=[t for t in train if t['family']!=r['family'] and t['category']==r['category']
             and t['token_length']==r['token_length'] and t['plural']==r['plural'] and t['normalized']!=r['normalized']]
    donor=min(matched,key=lambda t:(abs(len(t['normalized'])-len(r['normalized'])),order(t['case_id']))) if matched else None
    ps=dict(frame=flat,category=cat,identity=dist(r))
    if donor:ps['matched']=dist(donor)
    return dict(donor=donor['case_id'] if donor else None,p={m:v.tolist() for m,v in ps.items()})

def evaluate(data):
    train=[r for r in data if r['split']=='discovery' and r['measured']]
    held=[r for r in data if r['split']=='holdout' and r['measured']]
    for r in held:
        if train:r['forecast']=predict(r,train)
    matched=[r for r in held if r.get('forecast',{}).get('donor')]
    def families(rr):return len({r['family'] for r in rr})
    hist={c:families([r for r in matched if r['actual_class']==i]) for i,c in enumerate(COLORS)}
    dis=[r for r in matched if np.argmax(r['forecast']['p']['identity'][:11])!=np.argmax(r['forecast']['p']['matched'][:11])]
    capacity=families(train)>=24 and families(held)>=24 and families(matched)>=24 and sum(n>=3 for n in hist.values())>=3 and families(dis)>=12
    out=dict(discovery_n=len(train),heldout_n=len(held),discovery_families=families(train),heldout_families=families(held),matched_n=len(matched),matched_families=families(matched),
        prediction_disagreements_families=families(dis),colours_by_family=hist,inference_capacity=capacity,pass_gate=False,panels={})
    for name,keep in [('all',matched),('no_ties',[r for r in matched if not r['second']['tied']])]:
        if not keep:continue
        groups=defaultdict(list)
        for r in keep:groups[r['family']].append(r)
        fam_loss=np.array([[np.mean([-np.log(r['forecast']['p'][m][r['actual_class']]) for r in rr]) for m in METHODS] for rr in groups.values()])
        colour_groups={f:[r for r in rr if r['actual_class']<11] for f,rr in groups.items()};colour_groups={k:v for k,v in colour_groups.items() if v}
        acc={m:float(np.mean([np.mean([np.argmax(r['forecast']['p'][m][:11])==r['actual_class'] for r in rr]) for rr in colour_groups.values()])) if colour_groups else None for m in METHODS}
        rng=np.random.default_rng(3251);idx=rng.integers(0,len(groups),(50000,len(groups)))
        gain=fam_loss[:,:3]-fam_loss[:,3,None]
        bounds=np.quantile(gain[idx].mean(1),[.01/6,1-.01/6],axis=0)
        out['panels'][name]=dict(n=len(keep),families=len(groups),colour_n=sum(map(len,colour_groups.values())),loss=dict(zip(METHODS,fam_loss.mean(0).tolist())),
            confidence={m:bounds[:,i].tolist() for i,m in enumerate(METHODS[:3])},gain=dict(zip(METHODS[:3],gain.mean(0).tolist())),colour_accuracy=acc)
        if name=='all':out['pass_gate']=bool(capacity and np.min(bounds[0])>0 and acc['identity'] is not None and acc['identity']>max(acc['category'],acc['matched']))
    return out
