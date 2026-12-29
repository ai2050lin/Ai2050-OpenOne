"""P4742 offline audit. Direct pairwise distances and independent activation decomposition."""
from p4742_panel import *
import json
def verify(tag):
    d=R/tag;doc=read(R/f'{tag}.json');rows=doc['rows']
    r=read(R/f'{tag}_metrics.json')
    a=np.load(d/'scores.npz');L=dict(zip(read(d/'arms.json'),a['logits'].astype(float)))
    m=np.load(d/'map.npz');j=int(m['j']);path=m['path'].astype(float)
    z=m['z'][0].astype(float);H=doc['model']['blocks']-6
    n=len(z);i=np.arange(n);ix=i^4
    assert len({x['id']for x in rows})==784
    assert all(len(x['ids'])-1==p for x,p in zip(rows,m['pos']))
    assert all(rows[k]['pair']==rows[k^6]['pair']and rows[k]['id']==rows[k^2]['id']!=rows[k^4]['id']for k in range(n))
    e=np.load(d/'early.npz');s,t=np.triu_indices(11,1)
    def gaps(y):return y[:,s]-y[:,t]
    def accuracy(v):return np.mean((np.sign(gaps(v)*gaps(L['D']))+1)*.5)
    def err(k):return np.square(gaps(L[k])-gaps(L['nat'])).mean()
    def top(v):return np.sort(v)[:,-1]-np.sort(v)[:,-2]
    ma=lambda x:np.mean(np.abs(top(x)-top(L['D'])))
    values=[accuracy(e['p14'])-accuracy(e['p0']),ma(e['p14'])-ma(4*e['p14']),
            err('dropLate')-err('dropEarly'),err('aliasWrong')-err('alias')]
    errors={k:abs(r['main'][k]['mean']-v)for k,v in zip(['order','scale','new','alias'],values)}
    # Exact allocation of multiplicative difference to RMS and residual source.
    axis=m['axes'].astype(float)
    base=m['h14'].astype(float);final=m[f'h{H}'].astype(float);after=m[f'h{H+1}'].astype(float)
    errors['start']=abs(base@axis.T-path[0,:,:6]).max()
    errors['end']=abs(final@axis.T-path[-1,:,:6]).max()
    errors['exit']=abs(after@axis.T-path[-1,:,:18].reshape(n,3,6).sum(1)).max()
    def delta(x):return x-x[ix]
    def avg(x):return (x+x[ix])*.5
    def share(x,y):return (x*y).sum()/(y*y).sum()
    inv=1/path[-1,:,-1];attrib={};parts=[]
    for c,key in [(j,'gate'),(j+3,'up')]:
        initial=base@axis[c];att=path[:,:,6+c].sum(0);mlp=path[:-1,:,12+c].sum(0)
        raw=initial+att+mlp;proj=raw*inv
        if key=='gate':
            g=proj/(1+np.exp(-proj));scale=np.divide(delta(g),delta(proj),out=np.zeros(n),where=delta(proj)!=0)
        else:
            u=proj;scale=np.ones(n)
        components=np.stack([delta(x)*avg(inv)for x in [initial,att,mlp]]+[avg(raw)*delta(inv)])
        parts.append(components*scale)
    errors['product']=abs(g*u-z).max()
    comp=np.stack([parts[0]*avg(u),parts[1]*avg(g)])
    errors['mixed']=abs(comp.sum((0,1))-delta(z)).max()
    for key,w in zip(['gate','up'],comp):
        attrib[key]=dict(zip(['hs14','attention','mlp','rms'],[share(v,delta(z))for v in w]))
    assert max(errors.values())<.01,errors
    assert max(list(errors.values())[:4])<1e-7
    # Correct-class-free and same-length diagnostics, including length-stratified orientation.
    def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    w=delta(after-base);change=delta(base)
    lengths=np.array([len(v['N'])for v in rows]);sameSign=np.sign(delta(lengths)*delta(lengths)[i^2])
    groups={}
    for key,sel in [('aligned',sameSign>0),('opposed',sameSign<0),('tied',sameSign==0),('sameLength',(delta(lengths)==0)&(delta(lengths)[i^2]==0))]:
        if sel.any():
            cost=lambda k:np.square(gaps(L[k])[sel]-gaps(L['nat'])[sel]).mean()
            groups[key]=dict(pairs=int(sel.sum()//8),cos=(norm(w)*norm(w[i^2])).sum(1)[sel].mean(),
                        true=1-cost('alias')/cost('dropLate'),wrong=1-cost('aliasWrong')/cost('dropLate'))
    write(R/f'{tag}_verify.json',dict(checks=errors,attribution=attrib,length=groups,
             normEarly=np.median(np.linalg.norm(change,axis=1)),normLate=np.median(np.linalg.norm(w,axis=1)),
             earlyLateCos=(norm(w)*norm(change)).sum(1).mean()))
    print(tag,errors,attrib,groups['sameLength'] if 'sameLength'in groups else None)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:verify(tag)
