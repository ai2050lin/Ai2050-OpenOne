"""Precompute family-separated ridge coefficients for mapping to unseen-plant writes."""
from p4560_base import *
from scipy.optimize import linear_sum_assignment
MAP='prior aliasEmb alias8 own8 joint8'.split()
def ridge(K,fold):
    # Held-out rows receive intercept + linear kernel ridge (squared loss + .1 times squared coefficient norm).
    n=len(K);out=np.zeros_like(K,dtype=float)
    for f in range(5):
        a=np.flatnonzero(fold!=f);b=np.flatnonzero(fold==f)
        train=K[np.ix_(a,a)];test=K[np.ix_(b,a)]
        m=train.mean(0);mu=m.mean()
        A=train-m[None,:]-m[:,None]+mu
        B=test-m[None,:]-test.mean(1,keepdims=True)+mu
        coef=np.linalg.solve(A+.1*np.eye(len(a)),B.T).T
        out[np.ix_(b,a)]=coef-coef.mean(1,keepdims=True)+1/len(a)
    require(not out[fold[:,None]==fold[None,:]].any() and np.allclose(out.sum(1),1),'fold')
    return out
def gram(X):
    v=X/np.linalg.norm(X,axis=1,keepdims=True).clip(min=1.e-18)
    return v@v.T
def run(d,store):
    a,r,ix=bank();q,m,h=nowcase()
    labels=np.array([b['family']for b in a]);families=np.unique(labels)
    perm=np.random.default_rng(4560).permutation(len(families))
    fold=perm[np.searchsorted(families,labels)]%5
    wrong=np.arange(len(a));groups=defaultdict(list)
    length=np.array([x['pos'][6]-18 for x in r]).reshape(-1,2,2)[:,:,0]
    for j,v in enumerate(a):groups[v['genus'],v['gold']].append(j)
    for ids in groups.values():
        if len(ids)<2:continue
        z=length[ids];cost=np.abs(z[:,None]-z[None,:]).sum(2)
        np.fill_diagonal(cost,10000)
        i,j=linear_sum_assignment(cost)
        wrong[np.array(ids)[i]]=np.array(ids)[j]
    ok=wrong!=np.arange(len(a));equal=ok&(length==length[wrong]).all(1)
    require(np.array_equal(np.sort(wrong),np.arange(334))and ok.sum()==273 and (fold==fold[wrong]).all(),'derangement')
    good=(q['top'][q['idx'],0]==np.array([v['gold']for v in a])[:,None,None]).all((1,2))
    u,v=q['u'],q['v'];require(good.sum()==260 and (good[u]&good[v]).sum()==853,'prior')
    diff=[(i,j)for i,j in combinations(range(len(a)),2)if a[i]['genus']==a[j]['genus'] and a[i]['gold']!=a[j]['gold']]
    require(len(diff)==4,'different')
    equalpair=equal[u]&equal[v]
    controls=[]
    for j,w in enumerate(wrong):
        controls.append(dict(id=j,code=a[j]['code'],family=a[j]['family'],fold=fold[j],name=a[j]['names'][:2],
           wrong=a[w]['code']if ok[j]else '',equal=equal[j],perfect=good[j],strict=h['strict'][j],stable=h['strict'][j]&h['F'][j,1]))
    def load(l):
        arr=np.load(SRC59/'retest/local'/('names'+str(l)+'.npy'),mmap_mode='r')
        return arr[ix,0].reshape(334,4,5120).astype(float)
    emb=load(0);early=load(8)
    ws=[]
    for j in range(4):
        A=gram(early[:,j^2]);B=gram(early[:,j])
        ws.append([ridge(K,fold)for K in [A*0,gram(emb[:,j^2]),A,B,(A+B)/2]])
    w=np.array(ws).transpose(1,0,2,3).astype(np.float32)
    report(d,store,dict(controls=controls))
    pack(d,'field.npz',dict(fold=fold,wrong=wrong,ok=ok,equal=equal,good=good,u=u,v=v,plain=q['plain'],diff=np.array(diff),
         strict=h['strict'],stable=h['strict']&h['F'][:,1],w=w),store)
    print('sizes',np.bincount(fold),'donors',ok.sum(),equal.sum(),'pairs',len(u),equalpair.sum(),'F correct paired with F correct control',sum(good&good[wrong]&ok))
if __name__=='__main__':
    spec=dict(SPEC,arms=MAP,method='Old plant panel. Fixed 5 folded families via sorted family permutation seed 4560. KRR linear unit-vector cosine + intercept, lambda .1. For each of four target slots independently: mean training target, opposite form embedding sum, opposite F hs8 name sum, own F hs8 sum, average of their kernels. Features before suffix answer, no gold used. All labels of target fold excluded from fitted map. Wrong control fixed same genus/color derangement minimizing summed name lengths, same for both forms and prefixes. Exclude singletons. Prior questions exposed, no lockbox claim.',
        decision='Primary 853 F-perfect same color pairs, complement 1060 full. Report strict/EQ, both forms, within-pair and single. Positive teacher intervention and positive G and true vs same hue wrong, same vs swapped focus, superiority to baseline, family lower bounds >0. Require matched-dose joint to improve over self and self+wrong on contrast. No fixed cutoff copied from another protocol.')
    calc(protocol('kernel',spec,['kernel']),run)
