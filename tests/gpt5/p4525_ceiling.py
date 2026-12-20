"""Exact optimistic ceiling on a hue-only additive intervention for grouped scores. No fitted prediction."""
import p4524_base
from p4525_offset import *
B25=R25/'ceiling'
NEG25=-2**60

def constraints25(Z,y):
    # Binary32 values have exact integer multiples of 1/s. Strict edges can use 1/(12s):
    # a directed simple cycle has at most 11 arcs, every nonzero cycle sum has magnitude >=1/s.
    s=max(float(v).as_integer_ratio()[1] for v in np.unique(Z))
    need(s<2**40 and abs(Z).max()<1024 and (np.rint(Z*s)==Z*s).all(),'exact input')
    T=(Z*s).astype(np.int64)*12
    diff=T-T[np.arange(len(y)),:,: ,y][:,:,:,None]
    diff[np.arange(len(y)),:,:,y]=NEG25-1
    return T,diff+1,s
def witness25(M):
    # M[d,s] means bias[d] >= bias[s] + M[d,s].
    v=np.zeros(11,dtype=np.int64)
    for _ in range(11):
        w=np.maximum(v,(M+v[None,:]).max(1))
        if np.array_equal(v,w):return v
        v=w
    return None
def solve25(T,ineq,y,pairs,active,protect):
    n=len(y);p,q=pairs.T
    init=np.full((11,11),NEG25,dtype=np.int64)
    for a in range(11):
        idx=(y==a)[:,None,None]&protect
        if idx.any():init[a]=ineq[idx].max(0)
    need(witness25(init)is not None,'zero preserved')
    blocks=[]
    for k in active:
        M=init.copy()
        for i in pairs[k]:
            M[y[i]]=np.maximum(M[y[i]],ineq[i].max((0,1)))
        blocks.append(M)
    best=[];certificate=np.zeros(11,dtype=np.int64);visits=0
    # Monotone infeasibility prunes supersets. Skipping a feasible node still explores every other branch.
    def search(current,node,which):
        nonlocal best,certificate,visits
        candidates=[]
        for k in which:
            x=np.maximum(current,blocks[k])
            trial=witness25(x);visits+=1
            if trial is not None:candidates.append((k,x,trial))
        for r,(k,x,v)in enumerate(candidates):
            if len(node)+len(candidates)-r<=len(best):break
            hit=node+[k]
            if len(hit)>len(best):best=hit;certificate=v
            search(x,hit,[e[0]for e in candidates[r+1:]])
    search(init,[],list(range(len(active))))
    def score(v):
        Z=T+v;gold=Z[np.arange(n),:,:,y];Z[np.arange(n),:,:,y]=NEG25
        return gold>Z.max(3)
    old=score(np.zeros(11,dtype=np.int64));new=score(certificate)
    eligible=new.all((1,2));hits=np.flatnonzero(eligible[p]&eligible[q])
    need(new[protect].all() and len(hits)==len(best)and set(hits)==set(active[best]),'attainability')
    return dict(maxPairs=len(best),feasibilityCalls=visits,protected=int(protect.sum()),oneWitnessLostCorrectQuestions=int((old&~new).sum()),
         oneWitnessLostStableSpecies=int((old.all((1,2))&~eligible).sum()),hitIndices=hits.tolist()),certificate
def ceiling25(q,log):
    m,fields,z,y,w,f,masks=data25(q)
    P=np.load(C25/'local/panel.npz')['pairs'];i,j=P.T
    L=np.load(O25/'local/panel.npz');use=np.flatnonzero(L['H']>L['L'])
    T,U,s=constraints25(z[:,:,:,:11].astype(float),y)
    ok=U.max(3)<=0;stable=ok.all((1,2));old=stable[i]&stable[j]
    need(len(use)==28,'observed necessary bound')
    protections={'none':np.zeros_like(ok),'stable':np.broadcast_to(stable[:,None,None],ok.shape),'allRight':ok}
    rows=[];summary=[];vectors={}
    for h,(k,guard)in enumerate(protections.items()):
        result,v=solve25(T,U,y,P,use,guard)
        vectors[k]=v
        for idx in result.pop('hitIndices'):
            rows.append(dict(policy=k,pair=idx,A=m['a'][i[idx]]['taxon'],B=m['a'][j[idx]]['taxon'],original=bool(old[idx])))
        summary.append(dict(policy=k,**result))
        log(k,h+1,3)
    archive20(B25,active=use,**vectors)
    return dict(full=len(P),binaryCandidates=len(use),original=int(old.sum()),originalSpecies=int(stable.sum()),originalQuestions=int(ok.sum()),
        scale=12*s,limits='Post hoc algebraic oracle, not a prediction or edited model. All 11 group scores compete; original top tokens, generative answers and unseen cases are outside the certificate. Stable protects all 4 correct grouped answers for every originally fully correct species. allRight protects every originally correct individual grouped answer. One witness need not minimize damage.'),rows,summary
if __name__=='__main__':
    stage25(B25,ceiling25,'Follow up the 28 potentially feasible pairs under arbitrary per-hue offsets. Maximize simultaneous strict two-species four-question retrieval versus ALL 10 rival groups, one fixed vector for the entire cohort, with none, previously stable species, and every already-correct grouped answer protected. Exact integer feasibility by positive-cycle exclusion and subset branching. No changing scores used as natural answers, no tuning on future data.',[O25,C25,G25,V25,N25],['p4525_offset.py','p4525_contrast.py','p4525_behavior.py','p4525_capture.py'])
