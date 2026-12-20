"""P4478 frozen dictionary and signed dual certificates. No change to any model weights."""
import scipy, scipy.linalg as la
import p4477_address as old
from p4477_address import (p,n,r,BASE as LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64)
from p4477_natural import digest,validate_plan,Tokenizer,mat,nat
BASE=LAST.parent/'p4478';ROOT=BASE/'fit';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='ecab1d4241adef434ff15e76f86e82ca975b483cc73f2186eff257ddc2f18ef4'
RULE=('Before any new outputs. Reuse P4477 all 340 x4 flower prompts. Check Gram rank via Cholesky. '
 'Counterfactual B34 terminal x*SiLU(g9998) only. No shared weight changes. Target species, both names and orders '
 'unit response, all other source rows abs <=.10. Compare exact zero spill minimum norm, target-only least norm, '
 'minimum norm for .10 and equal-length interpolation. For each solution require max fit violation <2e-6, '
 'dual norm and minimax lower gaps <2e-6. Dual lower by Cauchy and target minus norm budget over l1 dual guards. '
 'Two conditions from scientific anchors: supplied name pairs for diagnostic only vs infer common by mean of '
 'two opposite-order hs32WD scores. Never use color or question index to select at inference. Exact dual features '
 'hs28,30 and B34; arithmetic and multiplicative composites vs B34 square, matched two-branch budget. '
 'Save continuous directions and predict peak spillover species before fresh acquisition. CPU 3 threads 1800s 1GiB.')
def make(entry,tag,title,hyp,method,rule,q,s,extra=(),gpu=False,layers=(0,),boundary='Native',generation=0):
    scripts=['p4477_natural.py','p4477_predict.py','p4477_address.py','p4478_fit.py']+list(extra)
    plan,_,_=r.make(entry,tag,title,hyp,method,rule,q,s,scripts,gpu,layers,boundary,generation)
    plan.update(objective='检验未给色的单物种花色定位、换问法后最坏干扰和同物果色保护。',
        alternatives='全秩有限插值、别名泄漏、非线性缩放、问法漂移、同色与词形相似。')
    plan['dataset'].update(id='p4478-'+tag,exposure='P4477 subjects and old frame exposed. Second field and changed frame held until frozen. Unseen guards relative to declared historical scope. No botanical truth claim.')
    plan['analysis']['method_version']='p4478-'+tag+'-v1'
    validate_plan(plan)
    return plan,q,s
def design():
    return make(__file__,'fit','P4478 有限表零外溢与第 9998 上投影最坏干扰的范数下界',
        '训练集精确插值已能零外溢，施加修改幅度约束后最坏干扰的优化才有增量。',
        '单位响应和同预算约束下以对偶不等式逐物种夹住最坏干扰。冻结早层读出并保留自动别名组。',RULE,
        p.data(),dict(ref=REF,seed=4478,t=.1,solver=scipy.__version__),[],False,[28,30,32,34],
        'P4477 old terminal matrices only. Efficacy on new wording unavailable.')
def prior():
    need(file_sha(LAST/'verification.json')==REF,'previous')
    b.prior(n)
def kernels(loc,part='main'):
    data=np.load(loc/f'{part}_address.npz')
    gate=f64(data['gate']);x=f64(data['x'])
    Z=x*(gate/(1+np.exp(-gate)))[:,None]
    for tag,l in [('L28',28),('L30',30)]:
        yield tag,f64(np.load(loc/f'{part}_hs{l:02d}.npy',mmap_mode='r')[:,3])
    yield 'Z',Z
def labels():
    # Assemble incidence by comparing actual names. The common name pairing is not used for auto selection.
    rows=p.data()['cases']
    latin=[v['noun'] for v in rows if v['name']=='taxon' and v['order']=='NP']
    common=[v['noun'] for v in rows if v['name']=='common' and v['order']=='NP']
    sims=np.load(n.D/'retrieval.npz')['hs32WD'].mean(0)
    need(len(set(latin+common))==680 and ((sims==sims.max(1,keepdims=True)).sum(1)==1).all(),'unique')
    pick=sims.argmax(1)
    words=np.array([v['noun'] for v in rows])[:,None]
    yt=(words==np.array(latin))|(words==np.array(common))
    ya=(words==np.array(latin))|(words==np.array(common)[pick])
    need((yt.sum(0)==4).all() and (ya.sum(0)==4).all(),'anchors')
    return latin,common,pick,np.hstack([yt,ya]).astype(float)
def solve(K,ids,t=.10):
    """Block active-set dual QP. Equality rows first; positive multipliers on signed bounds."""
    n=len(K);m=len(ids);protect=np.ones(n,bool);protect[ids]=False
    active=[];multipliers=np.zeros(0);ones=np.ones(m)
    rhs=la.solve(K[np.ix_(ids,ids)],ones,assume_a='pos',check_finite=False)
    target=np.zeros(n);target[ids]=rhs
    y=target.copy()
    for it in range(600):
        resp=K@y
        v=np.abs(resp)-t;v[ids]=0
        if active:v[[j for j,s in active]]=0
        if v.max()<2e-9:break
        # block pivot then one-at-a-time fallback if slow
        sort=np.argsort(-v)
        add=sort[:16 if it<40 else 1]
        for j in add:
            if v[j]>2e-9:active.append((int(j),float(np.sign(resp[j]))))
        multipliers=np.pad(multipliers,(0,len(active)-len(multipliers)))
        while True:
            ix=np.r_[ids,np.array([j for j,s in active],int)]
            sg=np.array([s for j,s in active])
            u=la.solve(K[np.ix_(ix,ix)],np.r_[ones,t*sg],assume_a='pos',check_finite=False)
            new=-sg*u[m:]
            drop=new < -1e-12
            if not drop.any():
                y[:]=0;y[ix]=u;multipliers=np.maximum(0,new);break
            # Only remove one if the entire entering block would otherwise be discarded.
            alive=~drop
            if it>=40:
                alpha=np.full(len(new),np.inf)
                alpha[drop]=multipliers[drop]/(multipliers[drop]-new[drop])
                vmin=alpha.argmin()
                multipliers+=(new-multipliers)*alpha[vmin]
                alive[:]=True;alive[vmin]=False
            active=[active[j] for j in np.flatnonzero(alive)]
            multipliers=np.maximum(multipliers[alive],0)
    else:raise ArithmeticError('active set')
    norm=np.sqrt(y@resp);mass=abs(y[protect]).sum()
    base=y[ids].sum();peak=abs(resp[protect]).max()
    bound=(base-norm*norm)/mass if mass>1e-10 else 0.
    need(abs(resp[ids]-1).max()<2e-6 and peak<=t+2e-6 and abs(peak-bound)<2.e-6,'certificate')
    return y,target,it
def risk(pred,Y):
    """Score all OTHER species for source diagnostic; no color labels."""
    a=np.abs(pred).copy();a[Y>0]=0
    return a.reshape(-1,4,2,a.shape[1]).max(1).reshape(-1,a.shape[1])
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,1800);log('start',0,684)
    latin,common,pick,Y=labels()
    save(D/'anchors.json',dict(latin=latin,common=common,pick=pick.tolist()))
    np.save(D/'targets.npy',Y)
    for i,(name,X) in enumerate(kernels(n.D)):
        K=X@X.T
        coef=la.cho_solve(la.cho_factor(K),Y)
        need(abs(K@coef-Y).max()<1.e-6,'zero spill fit')
        exact=coef.T@X
        np.save(D/(name+'.npy'),exact)
        log(name,i+1,684)
    # K is the final 9998 gated input Gram. Normalize by a scalar for stable dual solves.
    scale=np.sqrt(np.trace(K)/len(K));K=K/scale**2
    arr=[];starts=[];counts=[];cache={}
    for i,y in enumerate(Y.T):
        ids=tuple(np.flatnonzero(y).tolist())
        if ids not in cache:cache[ids]=solve(K,np.array(ids))
        z,w,c=cache[ids];arr.append(z);starts.append(w);counts.append(c)
        if i%40==39:log('dual',4+i,684)
    A=np.array(arr);T=np.array(starts)
    minimax=A@(X/scale)/scale;target=T@(X/scale)/scale
    length=lambda x:(x*x).sum(1)
    rho=np.sqrt(np.maximum(0,length(minimax)-length(target))/length(exact-target))
    need((rho<=1.000001).all(),'norm')
    mix=target+rho[:,None]*(exact-target)
    np.savez(D/'dual.npz',w=A/scale**2,rho=rho,steps=counts)
    for tag,key in [('Minimax',minimax),('Match',mix),('Target',target)]:np.save(D/(tag+'.npy'),key)
    log('done',684,684)
def certificate(X):
    Z,M,B,T=[np.load(D/(tag+'.npy')) for tag in ['Z','Minimax','Match','Target']]
    Y=np.load(D/'targets.npy').T;U=np.load(D/'dual.npz')['w']
    norm=lambda x:np.linalg.norm(x,axis=1)
    projected=U@X;dualnorm=norm(projected)
    def check(x):
        y=x@X.T
        need(abs(y[Y==1]-1).max()<1.e-6,'target')
        return abs(y*(1-Y)).max(1)
    z,m,bl,tar=map(check,[Z,M,B,T])
    a=(U*Y).sum(1);den=(abs(U)*(1-Y)).sum(1)
    floor=np.maximum(0,(a-norm(M)*dualnorm)/np.maximum(den,1.e-15))
    lower=(a-.10*den)/dualnorm
    need(abs(m-floor).max()<2.e-6 and abs(lower-norm(M)).max()<2.e-6 and z.max()<1.e-6 and
         abs(norm(M)-norm(B)).max()<1.e-6 and m.max()<=.100002 and m.min()>=.099998,'primal/dual')
    return dict(zero=z,minimax=m,match=bl,unconstrained=tar,lower=floor,norm=norm(M),budget=norm(M)/norm(Z),
        exact_norm=norm(Z),minnorm_lower=lower,gap=m-floor,match_gap=bl-m,active=(abs(U)>1.e-10).sum(1)-4)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    latin,common,pick,Y=labels()
    need(np.array_equal(Y,np.load(D/'targets.npy')),'labels')
    for tag,X in kernels(n.D):
        need(abs(X@np.load(D/(tag+'.npy')).T-Y).max()<1.e-6,'exact')
    v=certificate(X);stats=[];tab=[]
    for i in range(680):
        j=i%340
        tab.append(dict(mode='supplied' if i<340 else 'auto',taxon=latin[j],actual=common[j],
            inferred=common[pick[j]],ok=bool(pick[j]==j),**{k:float(x[i]) for k,x in v.items()}))
    for label,s in [('supplied',slice(0,340)),('auto',slice(340,None))]:
        stats.append(dict(group=label,**{k:float(np.median(x[s])) for k,x in v.items()},
            maxgap=float(np.max(abs(v['gap'][s]))),maxzero=float(v['zero'][s].max())))
    return dict(aliases=int((pick==np.arange(340)).sum()),directions=len(tab),results=stats),tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
