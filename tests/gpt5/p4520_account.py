"""Natural accounting in the B29 value basis at all name prefixes."""
from p4520_base import *
def slots20(addr):
    n=(addr>=0).sum(1)
    m=np.arange(int(n.max()))[None,:]
    ids=(addr>=0).argmax(1)[:,None]+m
    valid=m<n[:,None]
    ids=np.where(valid,ids,0)
    loc=addr[np.arange(len(n))[:,None],ids]
    need(np.array_equal(loc>=0,valid),'linear span')
    return np.maximum(loc,0),valid,ids
def stats20(delta,parts,g,labels,meta):
    share=shares20(delta,parts,g);out=[]
    for k,name in enumerate(labels):
        s=ci17(share[:,k])
        out.append(dict(**meta,stage=name,share=s[0],lo=s[1],hi=s[2]))
    return out
def account20(q,log):
    m,p,h,tr,te=addresses19()
    e=np.load(E20/'local/panel.npz')
    addr=e['addr'];i,j=e['pairs'].T;g=groups20(m,e['pairs'])
    loc,valid,ids=slots20(addr)
    weights=np.load(A19/'local/panel.npz')['weights'][:,[4,0]]
    v=B17(np.load(D19/'gqa.npz')['v']).astype(float)
    val=v[np.arange(len(p))[:,None],ids];w=np.take_along_axis(weights,ids[:,None,:],axis=2)*valid[:,None,:]
    W,eps=weight20(q)
    pr=np.load(D20/'projections.npz')
    raw,mid=pr['raw'],pr['mid']
    inverses=[];checks=[]
    for l in range(30):
        x=B17(np.concatenate([old20(m,p,l),np.load(D20/f'hs{l}.npy')]))
        invs=1/np.sqrt(np.einsum('ij,ij->i',x,x,dtype=float)/x.shape[1]+eps)
        inverses.append(invs)
        if l in [0,5,12,20,27,29]:
            check=x.astype(float)@W.T
            checks.append(float(np.linalg.norm(check-raw[l])/np.linalg.norm(check)))
        if l%3==2:log('read'+str(l),l+1,34)
        del x
    norm=np.stack(inverses);s=norm[-1,loc]
    actual=raw[-1,loc]*s[:,:,None]
    orig=float(np.linalg.norm((actual-val)[valid])/np.linalg.norm(val[valid]))
    need(orig<.01 and max(checks)<1.e-5,'value checks')
    names=['embedding']+[f'B{l}_{a}' for l in range(29) for a in ('att','mlp')]+['scale','round']
    aggre=['embedding']+[f'B{a}_{b-1}_{k}'for a,b in [(0,5),(5,12),(12,20),(20,27),(27,29)]for k in ('att','mlp')]+['scale','round']
    rows=[];summary=[];cohort=[];payload={}
    for d,form in enumerate(['NP','PN']):
        u,t=h[i,0,d],h[j,0,d]
        def combine(a,x):
            return np.einsum('ihj,ijk->ihk',a,x)
        aw=(w[u]+w[t])*.5
        delta=combine(aw,val[u]-val[t])
        base=aw*((s[u]+s[t])*.5)[:,None,:]
        shape=loc[u];other=loc[t]
        def send(a):return combine(base,a[shape].astype(float)-a[other])
        start=send(raw[0]);pieces=[start];prev=start
        for l in range(29):
            att=send(mid[l]);end=send(raw[l+1])
            pieces.extend([att-prev,end-att]);prev=end
        scale=combine(aw,(raw[-1,shape].astype(float)+raw[-1,other])*.5*(s[u]-s[t])[:,:,None])
        pieces.extend([scale,delta-prev-scale]);full=np.stack(pieces,1)
        compact=np.stack([full[:,0]]+[full[:,1+2*a+k:1+2*b:2].sum(1)for a,b in [(0,5),(5,12),(12,20),(20,27),(27,29)]for k in (0,1)]+[scale,delta-prev-scale],1)
        payload[form]=compact.astype(np.float32)
        for c,head in enumerate([14,10]):
            meta=dict(form=form,head=head)
            rows.extend(stats20(delta[:,c],full[:,:,c],g,names,meta))
            summary.extend(stats20(delta[:,c],compact[:,:,c],g,aggre,meta))
        log(form,31+d,34)
    archive20(X20,inverses=norm,**payload)
    return dict(stages=names,groups=aggre,projectionErrors=checks,finalError=orig,
        note='Signed vector accounting of name V variation conditional on actual mean attention weights. Not the full head difference; attention allocation separately in end. Addends are observed residual changes after BF16 rounding.'),rows,summary
if __name__=='__main__':
    stage20(X20,account20,dict(common=SPEC20,split='At each token split normalized difference by symmetric mean inverse RMS and changing scale. Unscaled projected name delta is telescoped after embedding and each residual branch; weighted by observed mean attention. Check FP32 vs FP64 at 6 fixed boundaries <1e-5. Relative final all-name projection error <.01. Discovery intervals conditional on frozen panels.'),[G20,E20])
