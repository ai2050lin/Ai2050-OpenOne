"""Independent arithmetic and a second combinatorial certificate. Same machine, no new inference."""
import p4524_base
from p4525_guard import *
from p4525_ceiling import *
from p4525_identity import *
import networkx as nx

def clique25(Z,y,P):
    # Independent formulation: upper bounds on bias[rival]-bias[correct], open half spaces.
    # Z are binary32 scores; all simple sums here are exactly representable in binary64.
    target=Z[np.arange(len(y)),:,:,y]
    s=max(float(v).as_integer_ratio()[1]for v in np.unique(Z))
    need(s*np.abs(Z).max()*1024<2**52,'exact simple path comparisons')
    residual=target[:,:,:,None]-Z
    residual[np.arange(len(y)),:,:,y]=np.inf
    good=residual.min(3)>0
    empty=np.full((11,11),np.inf)
    def build(mask):
        M=empty.copy()
        for a in range(11):
            take=mask&(y[:,None,None]==a)
            if take.any():M[a]=residual[take].min(0)
        return M
    def allowed(M):
        for k in range(11):
            M=np.minimum(M,M[:,k,None]+M[None,k,:])
            if (np.diag(M)<=0).any():return False
        return True
    candidates={}
    for h,ab in enumerate(P):
        M=empty.copy()
        for r in ab:M[y[r]]=residual[r].min((0,1))
        if allowed(M):candidates[h]=M
    kfile=np.load(B25/'local/panel.npz')
    need(np.array_equal(kfile['active'],list(candidates)),'candidate eligibility')
    table={}
    for row in readcsv16(B25,'pairs.csv'):
        key=row['policy'];K=int(row['maxPairs'])
        protect={'none':np.zeros_like(good),'stable':np.broadcast_to(good.all((1,2))[:,None,None],good.shape),'allRight':good}[key]
        base=build(protect)
        if not allowed(base):raise ValueError('self')
        V={k:np.minimum(M,base) for k,M in candidates.items()if allowed(np.minimum(M,base))}
        graph=nx.Graph();graph.add_nodes_from(V)
        for a,b in itertools.combinations(V,2):
            if allowed(np.minimum(V[a],V[b])):graph.add_edge(a,b)
        cliques=list(nx.find_cliques(graph));checked=set()
        # A feasible K+1 set must lie within a maximal pairwise-compatible clique.
        for clique in cliques:
            for sub in itertools.combinations(sorted(clique),K+1):
                if sub in checked:continue
                checked.add(sub)
                need(not allowed(np.minimum.reduce([V[k]for k in sub])),'ceiling exceeded')
        # Lower-bound witness checked against every raw score, independent of subset search.
        off=kfile[key].astype(float)/book(B25)['scale']
        A=Z+off;ref=A[np.arange(len(y)),:,:,y]
        ok=(A>=ref[:,:,:,None]).sum(3)==1
        stable=ok.all((1,2));hit=np.flatnonzero(stable[P].all(1))
        need(len(hit)==K and ok[protect].all() and int(protect.sum())==int(row['protected']),'lower certificate')
        table[key]=dict(maxPairs=K,eligible=len(V),largestPairwiseClique=max(map(len,cliques),default=0),checkedLarger=len(checked),maximalCliques=len(cliques))
    return table

def audit25():
    print(parent.now(),'integrity',flush=True)
    q=prior25();roots=[N25,G25,V25,C25,Q25,O25,B25,F25]
    stages={r.name:check25(r) for r in roots}
    for r in roots:
        plan=read(r/'offline_plan.json')
        need(plan['snapshot']==q['snapshot'] and plan['design']==q['design'] and all(stages[k]==v for k,v in plan['inputs'].items()),'lineage')
    m,fields,z,y,w,f,masks=data25(q)
    X=z[:,:,:,:11].astype(float);n=len(y)
    names=members25()
    token={id:c for c,group in enumerate(q['design']['choices'])for id in group}
    s=np.array([token.get(int(r[11]),-1) if r[13]>r[14]else -1 for r in z.reshape(-1,16)]).reshape(n,2,2)
    need(np.array_equal(w,s),'raw top')
    correct=(s==y[:,None,None]).all((1,2))
    g=defaultdict(list)
    for h,r in enumerate(names):g[r['family'],r['genus']].append(h)
    P=np.array([(a,b)for k,ids in sorted(g.items())for a,b in itertools.combinations(ids,2)if y[a]!=y[b]])
    M=np.load(C25/'local/panel.npz');a,b=P.T
    need(np.array_equal(M['pairs'],P) and np.array_equal(M['exact'],correct[P].all(1)),'different pairs')
    direct=np.einsum('pqrc,pc->pqr',X[a]-X[b],np.eye(11)[y[a]]-np.eye(11)[y[b]])
    need(abs(direct-M['D']).max()<1.e-10,'relative difference')
    for row in readcsv16(C25,'pairs.csv'):
        mask=masks[row['scope']][P].all(1)
        need(int(row['fw'])==((direct>0).all((1,2))&mask).sum()and int(row['correct'])==(correct[P].all(1)&mask).sum(),'counts')
    print(parent.now(),'absolute and relative answers',int(correct.sum()),len(P),flush=True)
    proof=clique25(X,y,P)
    print(parent.now(),'clique bounds',proof,flush=True)
    # Re-evaluate both directions using explicit maxima instead of rank matrices.
    R=np.load(Q25/'local/panel.npz')
    for label in ('chars','tokens','static','name12','answer34'):
        A=R[label];D=A-.5*(np.sort(A,axis=1)[:,-10:,:].mean(1)[:,None,:]+np.sort(A,axis=2)[:,:,-10:].mean(2)[:,:,None])
        need(np.max(abs(R[label+'_adjusted']-D))<1.e-12,'correction')
        for method,S in [(label,A),(label+'_adjusted',D)]:
            diag=np.diagonal(S,axis1=1,axis2=2).copy()
            U=S.copy();idx=np.arange(n);U[:,idx,idx]=-np.inf
            yes=((diag-np.maximum(U.max(1),U.max(2)))>1.e-7).all(0)
            need(np.array_equal(yes,(R['rank_'+method]==1).all((1,2))),'rank')
    U=np.load(AUX23/'local/panel.npz');F=np.load(F25/'local/panel.npz')
    mult=1.
    for tag,l,p in [('name12',12,0),('answer34',34,3)]:
        H=B17(np.load(D25/f'hs{l}.npy')[:,p]).astype(float)
        mult=mult*((H@U[tag+'_W'].T)/np.linalg.norm(H,axis=1)[:,None])
    err=float(abs(mult.T.reshape(64,n,2,2)-F['product']).max())
    need(err<1.e-10 and int((abs(mult.T.reshape(64,n,4)).max(2)>.1).sum())==book(F25)['out']['product']['violations'],'guard')
    result=dict(phase=4525,receipt=None,parent=H24,scope=MODE15,stages=stages,code={k.name:file_sha(k)for k in sorted(HERE.glob('p4525_*.py'))},
        snapshot=q['snapshot']['model_snapshot'],runner=dict(networkx=nx.__version__,numpy=np.__version__),n=n,correct=int(correct.sum()),
        nPairs=len(P),passed=int(correct[P].all(1).sum()),bounds=proof,maxProductError=err,
        limit='Same-machine, raw unique top and 11-group objectives kept separate. Algebraic ceiling limited to fixed scalar offsets per hue on the stored cohort. No parameter change, model editing, provenance independence or capacity claim.')
    out=R25/'audit.json'
    if not out.exists():save(out,result)
    need(read(out)==result,'audit')
    print(parent.now(),file_sha(out),err,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=3):audit25()
