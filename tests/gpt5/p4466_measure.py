"""One response per physical position. Score leakage without averaging away the worst case."""
import numpy as np
import p4466_address as a
from p4466_address import D,subjects,partitions,need,read,k,MODES,METHODS,pools
def panel(q,s,label,res,mag,ix,norm):
    exposed=label=='exposed_all'
    mode,method=label.split('_')
    mode='eight' if exposed else mode
    shared,P,blocks=pools(q,s,mode,method=='path',ix)
    out=[]
    for n,i in enumerate(s['endpoints']):
        v,m=res[n],mag[n]
        T=subjects(i)
        other=np.setdiff1d(np.arange(2048),T)
        peer=s['endpoints'][n^1];row=q['cases'][i]
        fit,guard=blocks[n]
        protect=other if exposed else np.r_[P,guard]
        train_max=float(m[protect].max())
        fit_min=float(v[fit].min())
        worst=float(v[T].min())
        final_peak=int(other[m[other].argmax()])
        pre_peak=int(m[2048:].argmax())
        x,y=np.argwhere(ix==pre_peak)[0]
        end=float(m[final_peak]);pre=float(m[2048+pre_peak])
        both=max(end,pre)
        out.append(dict(label=label,pair=n//2,index=i,case_id=row['case_id'],noun=row['noun'],field=row['field'],
            peer=q['cases'][peer]['noun'],fit_min=fit_min,train_max=train_max,key_norm=float(norm[n]),
            common_min=float(v[T[:4]].min()),scientific_min=float(v[T[4:]].min()),
            form0_min=float(v[T[[0,1,4,5]]].min()),form1_min=float(v[T[[2,3,6,7]]].min()),min8=worst,
            sibling_max=float(m[T^1].max()),peer_max=float(m[subjects(peer)].max()),
            guard_max=float(m[s['guards']].max()),final_max=end,prefix_max=pre,
            final_peak=final_peak,final_case=q['cases'][final_peak]['case_id'],prefix_peak=pre_peak,
            prefix_case=q['cases'][x]['case_id'],prefix_pos=int(y-64+len(q['cases'][x]['ids'])),
            ratio=both/worst if worst>0 else None,fit_pass=fit_min>=.5 and train_max<=.1*fit_min,
            target=worst>=.5,sibling=worst>=.5 and float(m[T^1].max())<=.1*worst,
            paired=worst>=.5 and float(m[subjects(peer)].max())<=.1*worst,
            final_pass=worst>=.5 and end<=.1*worst,pass_all=worst>=.5 and both<=.1*worst))
    group=dict(label=label)
    for col in ['fit_pass','target','sibling','paired','final_pass','pass_all']:
        yes=np.array([r[col] for r in out])
        group[col]=int(yes.sum());group[col+'_pairs']=int(yes.reshape(-1,2).all(1).sum())
    for col in ['fit_min','train_max','min8','common_min','scientific_min','form0_min','form1_min','peer_max',
                'sibling_max','guard_max','final_max','prefix_max','key_norm']:
        group[col]=float(np.median([r[col] for r in out]))
    return out,group

def score(q,s,first):
    ix=np.load(k.D/'prefix_map.npy')
    table=[];groups=[]
    with np.load(D/'responses.npz') as resp,np.load(D/'keys.npz') as keys:
        for mode in MODES+['exposed']:
            for meth in (['all'] if mode=='exposed' else METHODS):
                label=mode+'_'+meth
                v=resp[label] if meth!='constant' else np.ones((46,2048+len(k.prefix())))
                norm=np.linalg.norm(keys[label],axis=1) if meth!='constant' else np.zeros(46)
                rows,g=panel(q,s,label,v,np.abs(v),ix,norm)
                if meth not in ['unit','mean']:need(min(r['fit_min'] for r in rows)>.999,'training')
                if meth=='all':need(max(r['final_max'] for r in rows)<1e-6,'oracle')
                table+=rows;groups.append(g)
    return dict(scope='Simulated address at unrounded linear output. No inference or model mutation.',
        groups=groups,oracle_condition=read(D/'diagnostics.json')['oracle_condition']),table,groups
