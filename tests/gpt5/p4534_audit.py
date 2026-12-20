"""Independent recomputation of the held estimates; all old scores on this host."""
import p4524_base
from p4534_shared import *
from p4534_coverage import Q34,V34
from p4534_intervals import B34X
def audit34():
    print(parent.now(),'check',flush=True)
    q=prior34();roots=[M34,K34,F34,E34,S34,A34,D34,V34,B34X,L34,Q34,J34]
    stages={root.name:check34(root)for root in roots}
    for root in roots:
        spec=read(root/'offline_plan.json')
        need(spec['snapshot']==q['snapshot']and spec['design']==q['design']and
            all(stages[k]==v for k,v in spec['inputs'].items()),'dependencies')
    m=panel28(M34);K=panel28(K34);P=panel28(F34);e=panel28(E34);V=panel28(V34);H=panel28(Q34)
    a,b=m['pair'].T;t=m['scope_primary'];g=m['gen'];i=a[t];j=b[t];tr=np.flatnonzero(m['eligible'])
    held=np.flatnonzero(~m['dev']);need(not set(g[tr])&set(g[held]),'held')
    u=m['U'];z=e['obs'];gold=m['gold'];docs=docs31()
    need(len(np.unique(u))==7724 and len(i)==4308 and len(set(g[i]))==107,'population')
    rec=readcsv16(M31);hues=list(inv.HUES)
    need(all(docs[x]['code']==rec[y]['code']and rec[y]['color']==hues[gold[y]]for y,U in enumerate(u)for x in U.ravel()),'data')
    maps={j:k for k,keys in enumerate(q['design']['choices'])for j in keys}
    w=np.array([maps.get(int(r[11]),-1)if r[13]>r[14]else -1 for r in z.reshape(-1,16)]).reshape(len(u),4)
    good=(w==gold[:,None]).all(1);fixed=(w==w[:,:1]).all(1)&(w[:,0]>=0)
    stable=fixed[i]&fixed[j];distinct=stable&(w[i,0]!=w[j,0]);differs=np.flatnonzero(distinct)
    actual=np.sum(good[i]&good[j]);idx=np.arange(len(i))
    def gap(k):return z[k,:,:,gold[i]]-z[k,:,:,gold[j]]
    x=gap(i);y=gap(j);delta=x-y
    need(abs(delta-e['D'][t]).max()<1e-9,'contrast')
    order=(delta.min((1,2))>1.e-7);interval=(x.min((1,2))>y.max((1,2))+2e-7)
    separated=(x.min((1,2))>1e-7)&(y.max((1,2))< -1.e-7)
    correct=np.all(np.stack([np.all(z[k,:,:,gold[k]]>np.partition(z[k,:,:,:11],-2,axis=3)[:,:,:,-2]+1.e-7,axis=(1,2))&
          np.all(z[k,:,:,gold[k]]==z[k,:,:,:11].max(3),axis=(1,2))for k in [i,j]]),axis=0)
    counts=[int(v)for v in (order.sum(),interval.sum(),separated.sum(),correct.sum(),actual,stable.sum(),distinct.sum())]
    need(counts==[1018,162,39,1,0,1060,3],'gates')
    need(np.array_equal(interval,panel28(B34X)['one'][t]),'feasibility')
    # Directly fit ridge with training-centered kernels rather than a saddle-point system.
    mean=sum(K[s] for s in book(K34)['keys'])/len(book(K34)['keys'])
    Y=e['Y'];err=[];pred=P['pooled']
    for target in (0,1):
        k=mean[1-target];G=k[tr]
        Q0=k-k.mean(1)[:,None]-G.mean(0)[None]+G.mean()
        labels=np.stack([Y[tr,target],P['loo'][:,target]],1).reshape(len(tr),-1)
        beta=np.linalg.solve(Q0[tr]+np.eye(len(tr)),labels-labels.mean(0))
        yhat=Q0[held]@beta+labels.mean(0)
        err.append(float(abs(yhat-pred[held,target].reshape(len(held),-1)).max()))
        fam=m['family'][tr];rm=fam==fam[-1]
        direct=solve34(K['letters'][target][:,~rm],tr[~rm],Y[tr[~rm],target])
        err.append(float(abs(Y[tr[rm],target]-direct[tr[rm]]-P['loo'][rm,target]).max()))
    need(max(err)<1e-8,'fit')
    perm=V['mapping'];roster=V['top'];codes=np.unique(g[roster],return_inverse=True)[1]
    need(np.all(np.sort(perm,axis=1)==np.arange(len(roster))) and np.all(codes[perm]==codes),'permutation')
    q1=np.searchsorted(roster,i);q2=np.searchsorted(roster,j);y0=H['token']
    unique_gen=np.unique(g[i]);clusters=[np.flatnonzero(g[i]==h)for h in unique_gen]
    for row in [0,1,34,8192]:
        a0=roster[perm[row,q1]];b0=roster[perm[row,q2]]
        score=int(((y0[a0]==gold[i])&(y0[b0]==gold[j])).sum())
        need(score==H['tokenCounts'][row],'coverage')
        val=gap(a0)-gap(b0)
        total=float(np.mean([(val[s].min((1,2))>1e-7).mean()for s in clusters]))
        need(abs(total-V['Y'][row,0])<1e-10,'labels')
    # All-primary pooled exact joint events via explicit left/right scoring.
    signed=e['T'][t];by=[]
    for target in (0,1):
        def readContrast(k,slot):
            return pred[k,target,slot,:,gold[i]]-pred[k,target,slot,:,gold[j]]
        predD=readContrast(i,1)-readContrast(j,1)
        ok=np.ones(len(i),bool)
        for X,Y0 in [(predD,signed[:,target]),(readContrast(i,0),x[:,target]),(readContrast(j,0),y[:,target])]:
            ok&=(((X>1e-7)&(Y0>1e-7))|((X< -1e-7)&(Y0< -1e-7))).all(1)
        row=next(k for k in readcsv16(S34,'pairs.csv')if k['scope']=='primary' and k['method']=='pooled' and k['held']==['taxon','alias'][target])
        estimate=float(np.mean([ok[v].mean()for v in clusters]));by.append(estimate)
        need(abs(estimate-float(row['joint']))<1e-9,'joint')
    info=dict(phase=4534,scope=MODE15,receipt=None,parent=HASH34,snapshot=q['snapshot']['model_snapshot'],
        stages=stages,code={p.name:file_sha(p)for p in sorted(HERE.glob('p4534_*.py'))},
        checks=dict(gates=counts,fields=['order','fixedOffset','two','group','token','stable','distinct'],joint=by,
        predictionError=max(err),draws=len(perm),different=[[rec[i[k]]['code'],rec[j[k]]['code']]for k in differs]),
        limit='Same-host CPU local reanalysis of pre-exposed outcomes. No unseen confirmation, intervention or weight edit.')
    path=R34/'audit.json';emit28(path,info);print(parent.now(),file_sha(path),info['checks'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit34()
