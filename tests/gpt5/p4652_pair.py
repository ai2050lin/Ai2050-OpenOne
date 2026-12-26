"""Pair-derived orthogonal common and difference axes, matched on training only."""
from p4652_run import *
def margin(y,targets):
    mask=np.arange(11)==targets[:,None]
    return (y*mask).sum(-1)-np.where(mask,-np.inf,y).max(-1)
def scaled(arm,h):
    a,u,d=arm
    k=t.as_tensor(h,dtype=t.float32,device=C).expand(len(a))
    return mul(a,k),u,mul(d,k)
def projections(e,u,d):
    n=t.arange(64,device=C)^1
    H=norm(e);W=gram(u,d)
    a=unit(e);m=mul(d,1/W)
    q=t.cat([u,u[n]],1)
    cosE=(a*a[n]).sum((1,2))
    cosW=((u@u[n].mT)*(m@m[n].mT)).sum((1,2))
    arms=[]
    for b in [.25,-.25]:
        v=a+b*a[n];z=t.cat([m,b*m[n]],1)
        assert (gram(q,z).square()-(1+b*b+2*b*cosW)).abs().max()<1e-4
        arms.append((mul(unit(v),H),q,mul(z,W/gram(q,z))))
    return arms,arr(t.stack([H,W,cosE,cosW]))
@t.no_grad()
def run():
    s.init_scores()
    tag=s.tag[0]+'1';p=L/tag
    panel=read(DEST/(s.tag+'.json'))
    for j,r in enumerate(panel):r['rows'][9]=panel[j^1]['rows'][1]
    write(s.out/'run.json',dict(code=sha(Path(__file__)),base=sha(Path(__file__).with_name('p4652_run.py')),specialRole9='paired rewrite',panel=sha(DEST/(s.tag+'.json'))))
    rows=[r for o in panel for r in o['rows']]
    x,last=old.inputs([r['ids']for r in rows])
    w=np.load(p/'plantsteps.npz');target=w['targets'];ids=np.load(p/'plantgrad.npz')['ids']
    assert (target==target[np.arange(64)^1]).all()
    allids=[list(dict.fromkeys(k for k in list(a)+list(b)if k>=0))for a,b in zip(ids,ids[np.arange(64)^1])]
    K=max(map(len,allids))
    tok=t.tensor([k+[-1]*(K-len(k))for k in allids],device=C)
    # Stable common token order within each pair.
    tok[1::2]=tok[::2].clone()
    im=t.tensor([r['ids']+[-2]*(s.W-len(r['ids']))for r in rows],device=C)
    mp=(im[:,:,None]==tok.repeat_interleave(10,0)[:,None,:]).float()
    rowmap=((tok[:,:,None]==t.tensor(ids,device=C)[:,None,:])&(tok[:,:,None]>=0)).float()
    e=rowmap@t.tensor(w['ej'],device=C)
    u,d=[t.tensor(w[k],device=C)for k in ['uj','dj']]
    orig=e,u,d
    arms,stats=projections(*orig)
    ds=np.array([.25,.5,.75,1,1.25,1.5,1.75,2,2.5,3,4,6]if tag=='q1'else [.0625,.125,.1875,.25,.3125,.375,.5,.625,.75,1,1.5,2],np.float32)
    cal=forward(x,last,mp,[scaled(orig,0),orig]+[scaled(a,h)for a in arms for h in ds],1,1,35)[:,:,0]
    ref=np.load(p/'plantscores.npz')['scores'][[list(w['names']).index(k) for k in ('base','joint')],:,0]
    err=abs(cal[:2]-ref).max()
    assert err<.002 and np.isfinite(cal).all(),err
    base=cal[0];q=cal[2:].reshape(2,len(ds),64,11)
    l=margin(q,target);l0=margin(base,target)
    pick=np.where((l>=.25).any(1),np.where(l>=.25,l,np.inf).argmin(1),l.argmax(1))
    ii=np.arange(2)[:,None],pick,np.arange(64)
    grid=l[ii]
    valid=(l>0).all(0)
    fixed=np.where(valid,abs(l-.25).sum(0),np.inf).argmin(0)
    fixed=np.where(valid.any(0),fixed,np.minimum(l[0],l[1]).argmax(0))
    high=(l>=.25).argmax(1)
    ext=np.concatenate([np.broadcast_to(l0,(2,1,64)),l],1)
    lo=ext[np.arange(2)[:,None],high,np.arange(64)]
    hi=ext[np.arange(2)[:,None],high+1,np.arange(64)]
    lowdose=np.r_[0.,ds][high]
    trial=np.where((lo<.25)&(hi>=.25),lowdose+(ds[high]-lowdose)*(.25-lo)/np.maximum(hi-lo,1e-7),ds[pick]).astype('f')
    qt=forward(x,last,mp,[scaled(a,h)for a,h in zip(arms,trial)],1,35,51)[:,:,0]
    lt=margin(qt,target)
    use=(lt>0)&((grid<=0)|(abs(lt-.25)<abs(grid-.25)))
    sel=np.where(use,trial,ds[pick])
    np.savez(s.out/'cal.npz',q=q,base=base,ds=ds,stats=stats,pick=pick,fixed=fixed,trial=trial,qt=qt,sel=sel,use=use,err=err,ids=arr(tok))
    s.log('locked '+sha(s.out/'cal.npz'),51)
    plan=[scaled(a,h)for a,h in zip(arms,sel)]+[scaled(a,ds[fixed])for a in arms]
    y=forward(x,last,mp,plan,10,51,99)
    err=[abs(y[:2,:,0]-np.where(use[:,:,None],qt,q[ii])).max(),abs(y[2:,:,0]-q[:,fixed,np.arange(64)]).max()]
    np.savez(s.out/'eval.npz',scores=y,err=err,lock=sha(s.out/'cal.npz'))
    assert max(err)<.002 and np.isfinite(y).all(),err
if __name__=='__main__':
    old.B=DEST
    for k,h in read(DEST/'seal.json').items():
        if 'model-' not in k:assert sha(ROOT/k)==h,k
    log=s.log
    def monitor(msg,pct):log(msg+' rss/free/commit='+str(mem()),pct)
    s.log=monitor
    old.start(run)
