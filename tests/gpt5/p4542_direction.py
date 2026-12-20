"""Post-hoc test that path changes track the identities of the reference colors, not just a high relative R."""
from p4542_input import *
T=dict(scope='P4541 same last token, both directions. Primary W in aliases. Labels only score, never select changed heads or pairs. For pair A,B read m(A<-B)=delta(score_B-score_A) and its reciprocal; average cancels common shifts. Exclude same-color pairs for observed mean and cluster CI. Separate both-positive, >.125 score and across-order counts. Compare full native name change (not an intervention).',
 design='Test association on all edges including equal-label (contrast zero); fixed graph 658 alias pairs, scientific 91 secondary. Shuffle reference labels among species in the same genus, reuse same permutation for all their edges. Total 4000 with add-one p, seed 4542. Conditional reference if exchangeable, no population or causal identity claim. Require both orders in both readouts positive 95% family lower and one-sided p<.05 for W. Other arms descriptive. Ties fail. Alias pair overlap across orders not independent. No recoloring claim.')
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta']
    z=np.load(D/'causal/local/causal.npz');g=m['gold'][ix]
    a0=np.arange(len(ix));rows=[];cases=[]
    labels=ARMS[1:]+['wholeName']
    for r in (1,0):
        for o in (0,1):
            ab=np.flatnonzero((a0<2996)&(m['register'][ix]==r)&(m['order'][ix]==o)).reshape(-1,2)
            A,B=ab.T;flag=g[A]!=g[B]
            require(np.array_equal(flag,raw[A]//8<413),'label')
            su,first,inv=np.unique(m['subject'][ix[ab.ravel()]],return_index=True,return_inverse=True)
            key=ab.ravel()[first];inv=inv.reshape(-1,2)
            G=m['genus'][ix[key]]
            require(np.array_equal(g[key][inv],g[ab]) and (G[inv[:,0]]==G[inv[:,1]]).all(),'subject')
            rng=np.random.default_rng(4542);p=np.tile(g[key],(4001,1))
            for genus in np.unique(G):
                b=np.flatnonzero(G==genus)
                p[1:,b]=g[key][b][np.argsort(rng.random((4000,len(b))),axis=1)]
            _,invg,c=np.unique(G[inv[:,0]],return_inverse=True,return_counts=True)
            w=1/c[invg]/len(c);f=m['family'][ix[A[flag]]];ge=G[inv[flag,0]];agg=group(f,ge)
            base=dict(reg=r,order=o,pairs=len(A),species=len(key),different=int(flag.sum()),families=len(set(f)),genera=len(set(ge)))
            for mode in ['native','read']:
                L=z[mode][...,:11].astype(float)
                delta=np.concatenate([L[:,1:]-L[:,:1],(L[a0^1,:1]-L[:,:1])],axis=1)
                def loss(y):
                    return y[a0,:,g[a0^1]]-y[a0,:,g]
                M=loss(delta)[ab];both=M[flag];v=both.mean(1)
                other=loss(delta)[ab^2][flag]
                vv=(delta[A]-delta[B])*w[:,None,None]/2
                table=np.zeros((len(key),len(labels),11))
                np.add.at(table,inv[:,1],vv);np.add.at(table,inv[:,0],-vv)
                flat=table.transpose(0,2,1).reshape(-1,len(labels))
                perm=np.zeros((4001,len(labels)))
                for sl in np.array_split(np.arange(4001),20):
                    perm[sl]=flat[(p[sl]+np.arange(len(key))*11)].sum(1)
                require(np.allclose(perm[0],w@M.mean(1)),'permutation unit')
                for k,arm in enumerate(labels):
                    score=v[:,k];n=np.ones_like(score);ok=both[:,:,k]>0;hard=both[:,:,k]>.125
                    row=dict(**base,mode=mode,arm=arm,incident=int(ok.sum()),positive=int(ok.all(1).sum()),negative=int((both[:,:,k]<0).all(1).sum()),
                       threshold=int(hard.all(1).sum()),twoOrders=int((ok.all(1)&(other[:,:,k]>0).all(1)).sum()),
                       twoOrders125=int((hard.all(1)&(other[:,:,k]>.125).all(1)).sum()),allGraph=perm[0,k],
                       permP=float((1+np.sum(perm[1:,k]>=perm[0,k]-1e-12))/4001))
                    ratios(row,agg,margin=(score,n),win=(ok.all(1).astype(float),n))
                    rows.append(row)
                for b,(i,j) in enumerate(ab[flag]):
                    cases.append(dict(**base,mode=mode,A=ids[i],B=ids[j],goldA=g[i],goldB=g[j],toB=both[b,0,0],toA=both[b,1,0],whole=v[b,-1]))
    for k,y in [('direction',rows),('named',cases)]:check41(d,k+'.csv',y,store)
if __name__=='__main__':
    calc(protocol('direction',T,['causal','direction'],['effects']),run)
