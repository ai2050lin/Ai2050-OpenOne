"""Oracle-only attainable interval once previously held-out constraints are disclosed. Never a forecast."""
import time
import p4478_transfer as tr
from p4478_transfer import (fresh,lock,fit,p,n,r,BASE,LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,Tokenizer,mat,nat,make)
from scipy.linalg import solve
ROOT=BASE/'frontier';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='a4b366acc51e05bc85f9859222fa4a4945319e29b6e53faf03b8950670e2185a'
RULE=('ORACLE DIAGNOSTIC after forecasts have been scored, cannot promote this panel to blind evidence. Every 340 '
 'true synonym dictionary entry at B34, fixed terminal states 4912. Old four anchors equal 1, new four flower '
 'views >=.50, every other row abs<=.10 including repeats, fruit and external guards. No answer labels. '
 'Compute min norm primal upper and dual lower bounds and compare individually to old .10 optimal and old zero '
 'fit budgets. Claim impossibility only for certified lower above individual budget by >1e-6 relative; claim '
 'possible only for checked feasible upper at that budget. Require feasibility residual <2e-6 and interval gap '
 'relative <1e-5 for converged rows. If capped use full-rank equality witness and dual lower, flag undecided '
 'rows. Same-color both directions. No weight changes. CPU 3 threads, solve cap 750s plus checks, 1500s, disk1GiB.')
def design():
    return make(__file__,'frontier','P4478 揭示全部保护题后 4912 条固定输入的最小修改幅度夹界',
        '事先看见全部问题后，旧零干扰拟合所用长度足以支撑新约束。',
        '原四条单位响应，新四条至少一半。包含同物果题和所有其他物种，检查可行方向和对偶下界。',RULE,
        fresh.data(),dict(seed=4478,transfer=REF,native=tr.REF),['p4478_lock.py','p4478_fresh.py','p4478_transfer.py'],
        False,[34],'Full information oracle diagnostic, fixed pre-MLP input only.')
def prior():
    need(read(tr.PF)['plan_sha256']==REF,'preflight')
    b.prior(tr);b.prior(fit);b.prior(fresh)
def allx():
    def state(path):
        x=np.load(path/'main_address.npz')
        g=f64(x['gate'])
        return f64(x['x'])*(g/(1+np.exp(-g)))[:,None]
    return np.vstack([state(n.D),state(fresh.D)])
def labels():
    a=np.load(fit.D/'targets.npy')[:,:340]
    new=read(fresh.D/'questions.json')['cases']
    names=[x['taxon'] for x in new if x['set']=='main' and x['field']=='flower']
    test=(np.array(names)[:,None]==np.array(names[::4])).astype(float)
    need(len(names)==1360 and names[::4]==read(lock.D/'names.json'),'order')
    y=np.zeros((340,4912));y[:,:1360]=a.T;y[:,1360:2720]=.5*test.T
    return y
def optimize(K,y,start,deadline):
    """Dual active set. y=1 equality, y=.5 lower only, other rows box."""
    pos=np.flatnonzero(y==1);alias=np.flatnonzero(y==.5)
    active=[(j,-np.sign(start[j])) for j in np.flatnonzero(abs(start)>1.e-9) if y[j]==0]
    mult=np.array([abs(start[j]) for j,_ in active])
    z=start.copy()
    for it in range(450):
        if time.monotonic()>deadline:break
        prev=np.flatnonzero(z)
        resp=z[prev]@K[prev]
        v=abs(resp)-.1;v[pos]=0;v[alias]=.5-resp[alias]
        if active:v[[j for j,_ in active]]=0
        if v.max()<1e-8:return z,it,True
        count=40 if it<45 else 1
        cand=np.argpartition(-v,count)[:count]
        for j in cand:
            if v[j]>1.e-8:active.append((j,-1. if y[j]==.5 else float(np.sign(resp[j]))))
        mult=np.pad(mult,(0,len(active)-len(mult)))
        while True:
            ids=np.array([j for j,_ in active],int)
            signs=np.array([s for _,s in active])
            use=np.r_[pos,ids]
            rhs=np.r_[np.ones(4),np.where(y[ids]==.5,.5,signs*.10)]
            u=solve(K[np.ix_(use,use)],rhs,assume_a='pos',check_finite=False)
            vals=-u[4:]*signs;bad=vals< -1.e-11
            if not bad.any():
                z[:]=0;z[use]=u;mult=np.maximum(0,vals);break
            keep=~bad
            if it>=45:
                step=np.full(len(mult),np.inf)
                step[bad]=mult[bad]/(mult[bad]-vals[bad])
                k=int(step.argmin())
                mult+=(vals-mult)*step[k];keep[:]=True;keep[k]=False
            active=[active[k] for k in np.flatnonzero(keep)]
            mult=np.maximum(mult[keep],0)
    return z,it,False
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,1500);log('start',0,340)
    X=allx();Y=labels()
    K=X@X.T;scale=np.trace(K)/len(K);K/=scale
    start=np.pad(np.load(fit.D/'dual.npz')['w'][:340]*scale,((0,0),(0,len(X)-1360)))
    deadline=time.monotonic()+750
    Z=start.copy();ok=np.zeros(340,bool);steps=np.zeros(340,int)
    order=np.random.default_rng(4478).permutation(340)
    for k,j in enumerate(order,1):
        Z[j],steps[j],ok[j]=optimize(K,Y[j],start[j],deadline)
        if k in [1,3] or k%10==0:log('optimization',k,340)
    K0=Z@X/scale
    Z/=scale
    # Enforce exact signs for lower-only constraints; other inequalities are symmetric.
    Z[(Y==.5)&(Z<0)]=0
    if (~ok).any():
        K0[~ok]=solve(K,Y[~ok].T,assume_a='pos').T@X/scale
    np.savez(D/'solution.npz',primal=K0,dual=Z,ok=ok,iterations=steps)
    log('done',340,340)
def bounds(X,Y,k,z):
    resp=k@X.T
    norm=lambda v:np.linalg.norm(v,axis=1)
    target=resp[Y==1].reshape(len(Y),4)
    own=resp[Y==.5].reshape(len(Y),4)
    peak=abs(resp*(Y==0)).max(1)
    err=np.maximum.reduce([abs(target-1).max(1),.5-own.min(1),peak-.1])
    need(err.max()<2.e-6 and (z[Y==.5]>=0).all(),'feasibility')
    den=norm(z@X)
    lo=((z*Y).sum(1)-.1*(abs(z)*(Y==0)).sum(1))/den
    hi=norm(k)
    return lo,hi,err,own.min(1),peak
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    v=np.load(D/'solution.npz')
    X=allx();Y=labels()
    lo,hi,err,own,peak=bounds(X,Y,v['primal'],v['dual'])
    gap=1-lo/hi;ok=v['ok']
    need((abs(gap[ok])<1.e-5).all() and gap.min()>-1.e-5,'dual')
    norm=lambda t:np.linalg.norm(np.load(fit.D/f'{t}.npy')[:340],axis=1)
    Z=norm('Z');M=norm('Minimax')
    names=read(lock.D/'names.json')
    same=np.repeat([x['panel']=='same' for x in p.data()['cases'][::8]],2)
    data=[]
    for i,h in enumerate(names):
        data.append(dict(taxon=h,same=bool(same[i]),solved=bool(ok[i]),steps=int(v['iterations'][i]),lo=float(lo[i]),
            hi=float(hi[i]),old_zero=float(Z[i]),old_cap=float(M[i]),ratio=float(hi[i]/Z[i]),own=float(own[i]),
            peak=float(peak[i]),gap=float(gap[i]),err=float(err[i])))
    stats=[];report=dict(converged=int(ok.sum()),err=float(err.max()),gap=float(abs(gap).max()))
    for tag,budget in [('original',M),('zero',Z)]:
        for label,m in [('all',same|~same),('same',same),('diff',~same)]:
            possible=hi<=budget*(1+1e-8);impossible=lo>budget*(1+1e-6)
            need(not (possible&impossible).any(),'disjoint')
            info=dict(budget=tag,group=label,n=int(m.sum()),possible=int(possible[m].sum()),excluded=int(impossible[m].sum()),
                undecided=int((~(possible|impossible))[m].sum()),both=int(possible[m].reshape(-1,2).all(1).sum()),
                med_lo=float(np.median((lo/budget)[m])),med_hi=float(np.median((hi/budget)[m])))
            stats.append(info);report[tag+'_'+label]=info
    return report,data,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
