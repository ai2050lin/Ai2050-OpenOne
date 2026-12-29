"""Additional CPU diagnostics. Not confirmatory. Rebuild KRR on CPU on a subset and signed readout comparisons."""
from p4736_predict import *
def check(tag):
    d=R/tag;doc=read(R/f'{tag}.json');a=read(d/'arms.json');rows=doc['rows']
    m=read(d/'meta.json');U=np.load(d/'map.npz');h=np.load(R/f'{tag}_read.npz')
    F=np.load(d/'forecast.npz');f=F['p14'];tr,_=prep(tag);old=np.load(old35/tag/'forecast.npz')
    test=np.arange(0,960,29)
    error={}
    for k in ['0','8','14']:
        x=old['hs'+k][:,:1280].astype(float)
        mu=x.mean(1,keepdims=True)
        def cosine(t):
            q=t-mu
            return q/np.maximum(np.sqrt(np.sum(q*q,-1,keepdims=True)),1.e-12)
        def kernel(t):
            l,r,y=cosine(t)@cosine(x).transpose(0,2,1)
            return ((1+l)*(1+r)+y-1)/4
        weight=np.linalg.solve(kernel(x)+np.eye(len(tr))*.5,kernel(F['hs'+k][:,test].astype(float)).T).T
        error['forecast'+k]=float(abs(tr.mean(0)+weight@(tr-tr.mean(0))-F['p'+k][test]).max())
    assert max(error.values())<1e-5
    z=h['z'];j=m['unit'];unit=doc['units'][j];J=center(h['J']);s=np.load(d/'scores.npz')
    L=s['logits'].astype(float);Y=center(L[0]-L[a.index('zero')]);est=center(f[:,2:13])
    Z=f[:,0];dose14=dose(Z,est,f[:,13:24],m);new=h['new'];near=h['near']
    raw=h['hist'];T=U['T'].astype(float)[:,:,:,:,3+j]
    stages=np.stack([raw,raw+T[-2,0],raw+T[-2].sum(0),raw+T[-2].sum(0)+T[-1,0]])
    error['stage']=float(abs(stages[-1]-h['up']*U['rms'][:,:,0]).max())
    assert max(error.values())<.01
    # Exact Shapley split of squared error of the factorized prediction (can be signed).
    def err(z0,j0):return ((Y-z0[:,None]*j0)**2).sum(-1)
    AA,AP,PA,PP=err(z,J),err(z,est),err(Z,J),err(Z,est)
    expl=(PA-AA+PP-AP)/2
    answer=dict(error=error,sets={})
    for lab,sel in [('new',new),('near',new&near),('far',new&~near),('goodnear',new&near&h['both'])]:
        if not sel.any():continue
        row=dict(n=int(sel.sum()),mean_abs=[float(abs(x[sel]).mean())for x in (z,Z,dose14)],
            relative=[float(x[sel].sum()/PP[sel].sum())for x in (AA,expl,PP-AA-expl)],
            correct_sign=int((dose14[sel]*z[sel]>0).sum()),overshoot=int((abs(dose14[sel])>2*abs(z[sel])).sum()),
            sign_changes=[int((stages[l,0,sel]*stages[l+1,0,sel]<0).sum())for l in range(3)],
            nr_mismatch=[int((q[0,sel]*q[1,sel]<0).sum())for q in stages])
        answer['sets'][lab]=row
    examples={}
    for i in ([8,292]if tag=='qwen'else [962,8]):
        r=rows[i]
        examples[i]=dict(name=r['name'],text=r['text'],N=r['N'],R=r['R'],last=len(r['ids'])-1,
            g=float(U['gu'][0,i,j]),states=stages[:,[0,1],i].T.tolist(),up=h['up'][:,i].tolist(),
            pred=[float(x[i])for x in [z,f[:,1],Z,dose14]],E=h['E'][:,i].tolist(),top=s['tokens'][:,i,0].tolist())
    answer['examples']=examples
    if tag=='glm':
        B=np.load(R/'glm_split.npz');v=B['delta'];p=B['signs'];res={}
        # Conditional probability over the 11 colours only. Common offsets cancel.
        def ls(x):return x-np.logaddexp.reduce(x,axis=-1,keepdims=True)
        alt=ls(np.stack([L[-4:],np.load(d/'split.npz')['logits'][0,1:]],0))
        alt=(alt[0,1::2]-alt[0,::2]-alt[1,1::2]+alt[1,::2])[:,:,3]
        for i in np.r_[np.where(new&(p[0]>0))[0],961,962]:
            res[int(i)]=dict(name=rows[i]['name'],text=rows[i]['text'],correct=bool(h['correct'][i]),gray=B['gray'][:,i].tolist(),opp=B['opp'][:,i].tolist(),
                logp11=alt[:,i].tolist(),leave_min=B['leave'][:,i].min(-1).tolist(),resp=(v[:,:,i,3]-np.delete(v[:,:,i],3,axis=-1).mean(-1)).tolist())
        answer['glm']=res
        answer['positive_logp11']=(alt[:,new]>0).sum(1).tolist()
        answer['mean_logp11']=alt[:,new].mean(1).tolist()
        answer['reversals']=int((p[0,:960].reshape(-1,3)[:,1:].prod(1)<0).sum())
    write(R/f'{tag}_check.json',answer)
    print(tag,error,answer['sets']['near']if 'near'in answer['sets']else 'no near')
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:check(tag)
