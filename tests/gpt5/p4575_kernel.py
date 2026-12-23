"""Exploratory: direct local+history kernel as control for the bottleneck of 384 sampled channels."""
from p4575_positions import *
def main():
    check_write(AN,150*2**20)
    save(AN/'kernel_plan.json',dict(code=sha(Path(__file__)),time=clock(),after='position.json',scope='Exploratory. Freeze unit ridge. Five equal trace token kernels: own, uniform, recent, distant, interaction. Own and history normalized E. History decay 0.65, fixed length ordinal. Distant reverses causal prior positions only. Mask inference without cut data. No new fit on test.'))
    n=start[1336];ix=np.flatnonzero((owner<1336)&(owner%2==0));jx=ix+lens[owner[ix]]
    sample=np.r_[ix,np.arange(n,len(owner))]
    x=field('state',0,0)
    E=norm(x[sample])
    p=loc[sample]
    h=field('state',7,-1)-x
    y=.5*(h[ix]+h[jx]);truth=h[n:]
    total=len(ix);tr=start[1336:]-n
    def sums(v):return np.add.reduceat(v,tr,0)
    def mse(v):return float((v*v).mean())
    def demean(a):
        a=a.reshape(142,2,-1).copy()
        for g in set(gen):
            i=gen==g;a[i]-=a[i].mean(0)
        return a.reshape(284,-1)
    K=E[:total]@E[:total].T
    V=E[total:]@E[:total].T
    po=np.column_stack([np.ones(len(p),dtype='f4'),.25*np.eye(11,dtype='f4')[p]])
    offset=po[:total]@po[:total].T
    move=po[total:]@po[:total].T
    effects=[truth-(field('cut',7,j)[n:]-x[n:])for j in range(3)]
    def context(mode,cut=-1):
        a=np.zeros_like(E)
        for i in range(1,11):
            active=p>=i
            if (cut==0 and mode!='distant') or (cut==1 and mode=='distant'):
                if i==1:continue
            elif cut in (0,1):active&=p!=i
            if cut==2:continue
            ids=np.flatnonzero(active)
            weight=1 if mode=='uniform' else .65**(i-1)
            a[ids]+=weight*E[ids-i if mode!='distant' else ids-p[ids]+i-1]
        return norm(a)
    results={};scores={}
    for mode in ['own','recent','uniform','distant','interaction']:
        c=context(mode);c0=c[:total]
        def combine(k,left):
            if mode=='own':return k
            a=left@c0.T
            if mode=='interaction':return .5*k+.25*a+.25*k*a
            return .5*(k+a)
        # No available predecessor: use a constant indicator feature to keep the diagonal fixed.
        scale=0 if mode=='own' else .5
        miss=(p==0).astype('f4')
        train=combine(K,c0)+offset+scale*miss[:total,None]*miss[None,:total]
        alpha=la.solve(train+np.eye(total,dtype='f4'),y,assume_a='pos',check_finite=False)
        def apply(ct):
            empty=(np.linalg.norm(ct,axis=1)==0).astype('f4')
            return (combine(V,ct)+move+scale*empty[:,None]*miss[None,:total])@alpha
        g=apply(c[total:])
        delta=sums(g-truth)
        ce=[]
        for j in range(3):
            mask=apply(context(mode,j)[total:])
            ce.append(1-mse(g-mask-effects[j])/mse(effects[j]))
        scores[mode]=np.stack([(delta**2).mean(1),(demean(delta)**2).mean(1),np.add.reduceat(((g-truth)**2).mean(1),tr)/lens[test]],1).reshape(142,2,3)
        results[mode]=dict(pieces=mse(g-truth),summed=mse(delta),within=mse(demean(delta)),cutGain=ce)
        print(clock(),mode,results[mode],flush=True)
    for k in results:
        results[k]['recentAdv']=boot75(scores[k]-scores['recent'],family)
        results[k]['interactionAdv']=boot75(scores[k]-scores['interaction'],family)
    need(abs(results['own']['summed']-jsonread(AN/'position.json')['summed']['mse']['piece'])<.001,'baseline')
    save(AN/'kernel.json',results)
if __name__=='__main__':
    with threadpool_limits(limits=4):main()
