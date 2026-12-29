"""Absolute loss and transfer beyond reused pairings. Exploratory group intervals."""
from p4746_score import *
def run(tag):
    d=R/tag;m=np.load(d/'metrics.npz');raw=read(R/'groups.json')[:384]
    none=np.array([len({x['source']for x in g})==4 for g in raw]).repeat(8)
    q={k:m['mask_'+k] for k in ['main','plant','daily','clean','flower','season']}
    q['repaired']=np.pad(none,(0,len(q['main'])-len(none)))
    eligible=m['mask_dual'];ii=np.arange(len(eligible))
    for k in [5,7]:q['both_'+str(k)]=eligible&eligible[ii^k]
    z=m['costs'];tests=m['tests'];u=lambda k:m['arm'+str(k)][:,0]
    vals=np.column_stack([tests,u(0)-u(1),u(0)-u(2),u(4)-u(1),z[7]-z[6],z[8]-z[6]])
    out={}
    for key,sel in q.items():
        if not sel.any():continue
        X=vals[sel];rng=np.random.default_rng(4746)
        g=ii[sel]//8;ix=np.unique(g)
        means=np.stack([X[g==a].mean(0)for a in ix])
        boot=np.concatenate([means[rng.integers(0,len(ix),(100,len(ix)))].mean(1)for t in range(50)])
        out[key]=dict(n=len(sel[sel]),groups=len(ix),values=np.stack([means.mean(0),*np.quantile(boot,[.025,.975],axis=0)]).T.tolist(),
                      behavior=behavior(m['winners']==m['labels'],sel))
    write(R/f'{tag}_robust.json',dict(terms=list(read(R/f'{tag}_metrics.json')['tests'])+['U0-U1','U0-U2','U4-U1','wrong5-alias','wrong7-alias'],groups=out))
    print(tag,'absolute',np.round(out['main']['values'][8:11],4).tolist(),'new refs',np.round(np.array(out['repaired']['values'])[:8,0],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:run(tag)
