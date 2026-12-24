"""Natural writes and tangent rollout analysis, kept separate from causal replacement."""
from p4599_law import *
def getlaw():
    dr=valid99('law1')
    for k,v in jsonread(dr.parent/'offline_plan.json')['design']['extra'].items():check(D/k,v)
    chk=jsonread(dr/'numerical.json')
    need(chk['fd']<.03 and max(v for k,v in chk.items()if k!='fd')<.0005,'checks')
    z=np.load(dr/'output.npz');need(z['arms'].tolist()==lawarms and z['replay']<.0005,'dynamic')
    return dr,z,chk
def compute99(tag='law1',saveout=True):
    dr,z,chk=getlaw()
    panel=material()
    f=np.array([v['family']for v in panel[::2]])
    main=np.arange(len(f))<345
    true=center(z['y'][0]);src=center(z['y'])
    baseline=mse(true-src[1])
    trace=np.load(dr/'decomposition.npz')
    need(trace['labels'].tolist()==components,'components')
    coord=trace['dot'].astype(float);den=trace['den'].astype(float)
    E=np.load(dr/'fieldError.npz')
    answers=dict(numerical=chk,replay=float(z['replay']))
    for group,mask in [('main',main),('same',~main)]:
        g=Family(f[mask]);base=baseline[mask];entry={};totals={}
        errs={}
        for k,v in zip(lawarms,src):
            err=mse(true[mask]-v[mask]);errs[k]=err
            hit=v[mask].argmax(-1)==true[mask].argmax(-1)
            values=dict(gain=reg(g,err,base),top=g.ci(hit.mean(1)),both=int(hit.all(1).sum()))
            for idx,name in enumerate(['name','question']):
                values[name]=reg(g,E[k][mask,idx,0],den[mask,idx,0])
                values[name+'64']=reg(g,E[k][mask,idx,1],den[mask,idx,1])
                values[name+'MeanDrift']=ratio(g,E[k][mask,idx,2],den[mask,idx,0])
            entry[k]=values
        for idx,name in enumerate(['name','question']):
            for t0,basis in enumerate(['raw','64']):
                val=coord[:,:,:,idx,t0][:,mask,:];reference=den[mask,idx,t0]
                need(val.shape==(6,int(mask.sum()),len(components)),'layer/pair/term axes')
                acc=val.sum(0)
                cols={k:ratio(g,v,reference)for k,v in zip(components,acc.T)}
                contribution={k:ratio(g,acc[:,sl].sum(1),reference) for k,sl in [('selection',slice(4)),('value',slice(4,8)),('gate',slice(8,9)),('up',slice(9,10))]}
                need(abs(sum(q[0]for q in contribution.values())-1)<.0005,'identity')
                # Total signed contribution of each layer to the eventual B8..13 increment.
                profile=[[g.avg(v[:,sl].sum(1))/g.avg(reference)for sl in [slice(4),slice(4,8),slice(8,9),slice(9,10)]]for v in val]
                totals[name+basis]=dict(sources=cols,totals=contribution,layers=profile)
        comparisons={k:ratio(g,errs[k]-errs['coupled'],base)for k in ['null','linear','carrier']}
        answers[group]=dict(account=totals,recovery=entry,contrast=comparisons,base=g.avg(base))
    if saveout:save(D/'account.json',answers)
    else:need(jsonread(D/'account.json')==answers,'recompute')
    return answers
if __name__=='__main__':
    r=compute99()
    for k,v in r['main']['account'].items():print(k,[(q,round(w[0],4))for q,w in v['totals'].items()])
    for k,v in r['main']['recovery'].items():print(k,np.round(v['gain'],4),np.round([v[b][0]for b in ('name','question','top')],4))
