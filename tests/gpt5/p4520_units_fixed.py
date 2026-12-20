"""Name-token B27 MLP writes, ranked within discovery only. No perturbations."""
import p4517_base
from p4520_block import *
from scipy.sparse import csr_matrix
Y20=BASE20/'units_fixed'
def units20(q,log):
    m,p,h,tr,te=addresses19()
    e=np.load(E20/'local/panel.npz');loc,valid,ids=slots20(e['addr'])
    W=np.load(A19/'local/panel.npz')['weights'][:,[4,0]]
    W=np.take_along_axis(W,ids[:,None,:],axis=2)*valid[:,None,:]
    G=B17(np.load(D19/'gqa.npz')['v'])[np.arange(len(p))[:,None],ids]
    invs=np.load(X20/'local/panel.npz')['inverses'][-1,loc]
    c=np.load(DB20/'connection.npz')
    D=c['coeff'];norm=c['norm']
    z=B17(np.load(DB20/'z.npy',mmap_mode='r'))
    pr=np.load(D20/'projections.npz')
    actual=pr['raw'][28]-pr['mid'][27]
    observed=z@D
    err=float(np.linalg.norm(actual-observed)/np.linalg.norm(actual))
    need(err<.08,'column reconstruction')
    def rows(ix):
        return np.array([(a,b) for k,g in bygen17(m,ix) for a,b in itertools.combinations(g,2) if len(p[h[a,0,0]]['spans']['N'])==len(p[h[b,0,0]]['spans']['N'])])
    def sample(pairs,d,head):
        a,b=h[pairs[:,0],0,d],h[pairs[:,1],0,d]
        avg=(W[a,head]+W[b,head])*.5
        val=np.einsum('ij,ijk->ik',avg,G[a].astype(float)-G[b])
        amp=avg*(invs[a]+invs[b])*.5
        col=np.concatenate([loc[a],loc[b]],1);co=np.concatenate([amp,-amp],1)
        row=np.arange(len(pairs))[:,None]*np.ones_like(col)
        pool=csr_matrix((co.ravel().astype('f'),(row.ravel(),col.ravel())),shape=(len(pairs),len(z)))
        pool.eliminate_zeros()
        return val,pool@z,pool@actual
    trp=rows(tr);tep=rows(te)
    need(np.array_equal(tep,e['pairs']),'test pairs')
    train=groups20(m,trp);test=groups20(m,tep)
    merit=[];energy=[]
    for d,head in itertools.product(range(2),repeat=2):
        truth,x,_=sample(trp,d,head)
        wt=np.zeros(len(x));weight=np.zeros(len(x))
        for key,g in train:
            wt[g]=1/np.square(truth[g]).sum()/len(train);weight[g]=1/len(g)/len(train)
        merit.append(np.einsum('ic,ic->c',x,(truth*wt[:,None])@D.T))
        energy.append((weight@np.square(x))*np.square(norm))
    merit=np.mean(merit,0);energy=np.mean(energy,0)
    sort=lambda a:np.argsort(-a,kind='stable')
    pick=dict(focus=sort(merit),energy=sort(energy),static=sort(np.linalg.norm(D,axis=1)),
              random=np.random.default_rng(4520).permutation(len(norm)))
    log('rank',1,5)
    rep=[];cases=[]
    for d,head in itertools.product(range(2),repeat=2):
        truth,x,actual0=sample(tep,d,head);den=np.square(truth).sum(1)
        family=[k[0]for k,g in test];proj=x@D
        def estimate(y):
            c=(y*truth).sum(1)
            return np.array([c[g].sum()/den[g].sum()for k,g in test])
        scores={'all':estimate(proj),'withRounding':estimate(actual0)}
        for method,idx in pick.items():
            for count in [1,16,128]:
                v=idx[:count];scores[method+str(count)]=estimate(x[:,v]@D[v])
        data=np.stack(list(scores.values()),1)
        weights=draw14(family);dist=(weights@data)/weights.sum(1)[:,None]
        for n,tag in enumerate(scores):
            ci=ci17(dist[:,n]);delta=ci17(dist[:,n]-dist[:,list(scores).index('energy128')])
            rep.append(dict(form=['NP','PN'][d],head=[14,10][head],method=tag,share=ci[0],lo=ci[1],hi=ci[2],vsEnergy128=delta[0],diffLo=delta[1],diffHi=delta[2]))
        for order,k in enumerate(pick['focus'][:128]):
            ci=ci16(estimate(x[:,k,None]*D[k]),family)
            cases.append(dict(form=['NP','PN'][d],head=[14,10][head],rank=order+1,unit=k,train=merit[k],share=ci[0],lo=ci[1],hi=ci[2]))
        log('evaluate',2+2*d+head,5)
    archive20(Y20,merit=merit,energyValues=energy,trp=trp,**pick)
    return dict(error=err,nTrain=len(trp),nTest=len(tep),trainGenera=len(train),focus=pick['focus'][:16].tolist(),energy=pick['energy'][:16].tolist(),
        limit='B27 chosen after observing all samples. Conditional discovery ranking, not new confirmation. Natural writes measured in head V variation, no necessity or storage claim.'),cases,rep
if __name__=='__main__':
    stage20(Y20,units20,dict(common=SPEC20,posthoc='Rank B27 products by signed raw change through down and V29, fixed average across the two layouts and heads, equal genus within 18 discovery families. Compare 1/16/128 selected vs activation energy times down norm, static projected down norm, fixed seed sample. Test relatives include sibling features. Relative error to total B27 write <.08.'),[B20,E20,G20,X20],['p4520_block.py','p4520_features.py','p4520_account.py'])
