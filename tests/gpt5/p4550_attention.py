"""Frozen per-head attention, compare complete and partial list name spans."""
from p4550_base import *
from p4550_native import PROBE
from scipy.special import logsumexp
def groups(items,other=False):
    code=np.array([v['group']for v in items])
    cases0={'core':np.isin(code,['primary','same']),'primary':code=='primary','same':code=='same'}
    if other:cases0.update(assay=code=='assay',extra=code=='extra')
    for name,ok in cases0.items():
        if not ok.any():continue
        items0=[items[j]for j in np.flatnonzero(ok)]
        yield dict(group=name,**meta49(items0)),ok,group49(items0)
def run(d,store):
    p=panel();items=p['items'];n=len(items)
    plan=read(D/'native/offline_plan.json')['design']
    h=np.asarray(plan['heads'])
    require(plan['probe']==PROBE and not h[:,2].any(),'site')
    qk=np.load(D/'native/local/field.npz')['qk'].astype(float)
    x,b,y,e,z,k,u,f=np.array([r['pos']for r in p['styles']['name']]).T
    require(np.all((b-x)==(e-y))and np.all((k-z)<z),'count control')
    col=np.arange(64)[None]
    def regions(i,j):
        allowed=(col>=i[:,None])&(col<j[:,None]);last=col==j[:,None]-1;first=col==i[:,None]
        return dict(full=allowed,first=first,last=last,inner=allowed&~first&~last,nonfinal=allowed&~last)
    left,right=regions(x,b),regions(y,e)
    prior=np.load(SRC49/'test/local/field.npz')['heads']
    prior0=np.array([row['pair']for row in items]);inc=prior0>=0
    old=prior.reshape(-1,8,40,40,3,2)[prior0[inc],:,:,:,:,:].reshape(-1,40,40,3,2)[:,h[:,0],h[:,1],0,0]
    results=[];packed={}
    for form in left:
        valid=left[form].any(-1)
        require(np.array_equal(valid,right[form].any(-1)),'symmetric')
        def L(a):
            return logsumexp(np.where((a|(~valid[:,None]&(col==0)))[:,None,None],qk,-np.inf),-1)
        odds=L(left[form])-L(right[form])
        if form=='full':
            drift=np.abs(old.astype(float)-odds[np.repeat(inc,8),0].astype('f2'))
            print('prior odds drift rounded',drift.max(),np.count_nonzero(drift))
            require(drift.max()<.01,'old QK')
        ok=valid.reshape(n,2,4).all(-1)
        o=odds.reshape(n,2,2,2,len(PROBE),2,8).mean(-1)
        D0=signed(o);sgn=np.array([[1,-1],[-1,1]])
        slot=score49(o*sgn[None,None,:,:,None,None]).mean((2,3))
        packed[form]=np.where(ok[:,:,None,None],D0,np.nan);packed[form+'Cue']=np.where(ok[:,:,None,None],slot,np.nan)
        for row,keep,ag0 in groups(items):
            for r in [0,1]:
                ix=keep&ok[:,r]
                if not ix.any():continue
                cut=[items[j]for j in np.flatnonzero(ix)];agg=group49(cut)
                for a,key in enumerate(PROBE):
                    if form!='full'and a:continue
                    for t0,name in enumerate(['early','ctrl']):
                        g=D0[ix,r,:,t0];f0=g[:,0];c=g[:,PROBE.index('control')]
                        entry=dict(group=row['group'],**meta49(cut),reg=r,model=name,arm=key,part=form)
                        u0=g[:,a];v=slot[ix,r,:,t0]
                        base=score49(packed['full'][ix,r,0,t0])
                        out=dict(rate=score49(u0),slot=v[:,a],L=u0,loss=base-score49(u0),drop=f0-u0,
                            vsCtrl=score49(c)-score49(u0),vsCtrlL=c-u0,slotLoss=v[:,0]-v[:,a],
                            beyond=score49(u0)-score49(D0[ix,r,a,1]))
                        results.append(summary49(entry,agg,out))
    check41(d,'attention.csv',results,store)
    if store:np.savez(d/'byPair.npz',**packed)
    else:
        z0=np.load(d/'byPair.npz')
        require(all(np.array_equal(z0[k],v,equal_nan=True)for k,v in packed.items()),'pair scores')
if __name__=='__main__':
    spec=dict(SPEC,analysis='QK for native and changes in name integration only; both list spans always visible. Absent positions (e.g. internal when two pieces) excluded in both arms, joint validity by register. L averaged across frozen heads before tested D sign and uncorrected query choice. Compare loss vs preceding-key count control (different distances and content).')
    calc(protocol('attention',spec,['native','attention'],['sample','native']),run)
