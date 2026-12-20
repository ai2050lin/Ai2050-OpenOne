"""Lower bound via the reverse triangle inequality. No hidden-vector directions from norms."""
from p4496_base import *
ROOT=BASE/'energy';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior96()
def design():
    return plan96(__file__,'energy','旧物名轨迹在哪一段开始与一阶预报分开',
       '满档减法比四分之一档更早出现持续的幅度偏离，且仅缩放一阶向量不能恢复两头的变化。',
       '用旧的逐名平方范数，反三角不等式给出幅度偏离下界。头部另给逐题最优增益上界。',
       'P4495 energy arrays only, B5..29 both signs all four doses. Per-frame pooled norm error lower bound '
       'sqrt(sum (targetNorm - predNorm)^2 / sum targetNorm^2). First of 3 consecutive blocks with '
       'lower 95% simultaneous family bootstrap band >.10 in both frames, max absolute deviations '
       'over 8 doses, 2 frames, 25 blocks, 4000 seed4475. Report absence. Diagnostic only. '
       'At V allow oracle scalar per question and per head, no transfer. R ceiling <.6 both panels on '
       'single records at large subtraction argues against scale alone. Interaction not a bound. CPU 900s 72 MiB.',
       dict(arms=ds.BR,order=ds.ORDER))
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=REF96))
def bounds(q):
    u=np.sqrt(np.load(pp.D/'energy.npy').astype(float)[:,ds.ORDER]).transpose(1,2,0).reshape(8,2,85,4,25)
    p=np.sqrt(np.load(st.D/'energy.npy').astype(float)[:,:,0]).T.reshape(1,2,85,4,25)
    pred=p*np.abs(ds.BR)[:,None,None,None,None]
    num=((u-pred)**2).sum(3);den=(u*u).sum(3)
    est=np.sqrt(num.sum(2)/den.sum(2))
    f=fam(q);families,ids=np.unique(f,return_inverse=True)
    sel=np.random.default_rng(4475).integers(len(families),size=(4000,len(families)))
    weights=np.stack([np.bincount(v,minlength=len(families)) for v in sel])[:,ids]
    def sample(x):return weights@x.transpose(2,0,1,3).reshape(85,-1)
    dev=np.abs(np.sqrt(sample(num)/sample(den))-est.ravel())
    width=float(np.quantile(dev.max(1),.95))
    return u,pred,est,width
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *args:None
    log('start',0,8);rows=names(q)
    u,pred,est,w=bounds(q)
    modes,scales,active=ds.data(q);need(active,'dose')
    p=np.load(st.D/'trace.npy')[:,0].astype(float)
    rep=dict(width=w);tab=[];out=[]
    for i,level in enumerate(ds.BR):
        y=modes['V'][:,i];t0=level*p
        def gain(n):
            x=t0.reshape(N,n,-1);target=y.reshape(x.shape)
            v=x*((target*x).sum(-1,keepdims=True)/(x*x).sum(-1,keepdims=True).clip(1e-18))
            return measure(y,v.reshape(N,-1),t0,fam(q))
        hit=est[i].min(0)-w>.10
        onset=next((j+5 for j in range(23) if hit[j:j+3].all()),None)
        rep[str(level)]=dict(onset=onset,perCase=gain(1),perHead=gain(2))
        for j,fr in enumerate(FRAMES):
            for l,v in enumerate(est[i,j]):
                out.append(dict(multiplier=level,frame=fr,block=l+5,bound=float(v),low=max(0.,float(v-w)),high=float(v+w)))
        for j,r in enumerate(rows):
            a=u[i].reshape(-1,25)[j];b0=pred[i].reshape(-1,25)[j]
            tab.append(dict(case=r['case_id'],multiplier=level,max_abs_norm_error=float(abs(a-b0).max())))
        log('level',i+1,8)
    if first:np.save(D/'bound.npy',est)
    need(np.array_equal(np.load(D/'bound.npy'),est),'readback')
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
