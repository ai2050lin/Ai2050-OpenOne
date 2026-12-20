"""Exposed mathematical feasibility only. Add worst prefix constraints without using labels."""
import p4466_run as b
import p4466_address as a,p4466_measure as ev
from p4466_run import np,read,save,need,k,subjects,BASE,HERE,src
from threadpoolctl import threadpool_limits
ROOT=BASE/'capacity'
D=ROOT/'local'
PF=ROOT/'preflight.json'
LABEL='exposed_all'
RULE=('P4466 development after observing prefix errors on exact final fit. Diagnostic only. '
 'All 2048 final prompts, all 23638 unique prefixes and index membership exposed. '
 'No unseen cases, no answers. Fit all 46 addresses jointly with shared constraints. '
 'Require each of eight finals at one and all other finals zero within 1e-6. '
 'Add up to 8 highest distinct prefix rows per direction above .05 each iteration, set to zero. '
 'Repeat until all <=.05 or 12 iterations or >=6144 total equality rows, whichever first. '
 'Report at .10 and .05 separately on all positions. Success exhibits feasibility for this '
 'finite sample and unrounded rank-one changes only. Failure cannot show infeasibility. '
 'FP64, CUDA>=8GiB free, host>=7GiB, disk 2GiB, 1800s. No inference, no registered editing.')
def design():
    return b.make(__file__,[HERE/'p4466_address.py',HERE/'p4466_measure.py'],'P4466 全暴露下末位等式加最坏前缀约束的有限集可行性',
        '加前缀等式后，全暴露的单次秩一写入可以分开有限样本的所有位置。','将各方向最坏前缀加入零等式，求最小范数解并复算所有位置。',
        RULE,'capacity','All exposed. Exact final interpolation, prefix guards. No validation.',
        dict(parent_address='a060cf3af44c64599e17bec6dc5391cde9e18294ba048fac3f6126a3ad4e3b6e'),True)
def prior():
    b.natural();b.prior(a)
    need(b.file_sha(a.D/'index.json')=='a060cf3af44c64599e17bec6dc5391cde9e18294ba048fac3f6126a3ad4e3b6e','parent')
def choose(v):
    ids=set()
    for row in np.abs(v[:,2048:]):
        rank=np.argsort(-row,kind='stable')[:8]
        ids.update(2048+int(i) for i in rank if row[i]>.05)
    return sorted(ids)
def expected(s):
    t=np.zeros((46,2048))
    for n,i in enumerate(s['endpoints']):t[n,subjects(i)]=1
    return t
@threadpool_limits.wrap(limits=4)
def compute(q,s):
    import torch as t
    import scipy.linalg as la
    log=a.loggers(D,1800);Z=a.inputs()
    T=expected(s)
    with np.load(a.D/'responses.npz') as f:v=f[LABEL]
    order=np.arange(2048)
    history=[]
    for loop in range(13):
        peak=np.abs(v[:,2048:]).max(axis=1)
        need(np.max(abs(T-v[:,:2048]))<1e-6,'final equalities')
        extra=choose(v) if loop<12 and len(order)<6144 else []
        history.append(dict(iteration=loop,size=len(order),peak=float(peak.max()),p50=float(np.median(peak)),
                        count10=int((peak<=.10).sum()),count05=int((peak<=.05).sum()),add=extra))
        log('constraints_'+str(len(order)),loop+1,13)
        save(D/'history.json',history)
        if not extra:break
        order=np.r_[order,extra]
        X=Z[order].double()
        A=(X@X.T).cpu().numpy()
        A=la.cho_factor(A,lower=True,overwrite_a=True)
        W=la.cho_solve(A,np.pad(T.T,[(0,len(order)-2048),(0,0)]))
        keys=t.from_numpy(W.T.copy()).cuda()@X
        del X,A
        v=np.concatenate([(keys@chunk.double().T).cpu().numpy() for chunk in Z.split(4096)],axis=1)
        need(np.isfinite(v).all() and np.max(abs(v[:,order[2048:]]))<1e-6,'prefix equalities')
    np.save(D/'responses.npy',v)
    np.save(D/'keys.npy',keys.cpu().numpy())
    np.savez(D/'coefficients.npz',rows=order,dual=W)
    log('done',13,13)
def score(q,s,first):
    v=np.load(D/'responses.npy')
    keys=np.load(D/'keys.npy')
    records=read(D/'history.json')
    T=expected(s)
    with np.load(D/'coefficients.npz') as proof:
        need(np.array_equal(np.r_[np.arange(2048),[i for row in records for i in row['add']]],proof['rows']),'rows')
        need(np.max(abs(v[:,proof['rows'][2048:]]))<1e-6 and np.max(abs(v[:,:2048]-T))<1e-6,'constraint')
    rows,g=ev.panel(q,s,LABEL,v,np.abs(v),np.load(k.D/'prefix_map.npy'),np.linalg.norm(keys,axis=1))
    need(g['pass_all']==records[-1]['count10'],'results')
    return dict(scope='All-exposed feasibility, no generalization.',groups=[g],iterations=len(records)-1,
        worst=float(np.max(abs(v[:,2048:]))),n05=int((np.max(abs(v[:,2048:]),axis=1)<=.05).sum())),rows,[g]
if __name__=='__main__':b.execute(src.arguments(),ROOT,design,compute,score,prior,True,2)
