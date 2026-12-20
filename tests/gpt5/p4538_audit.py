"""Same-host integrity audit, independent arithmetic on historical outputs. No inference."""
import p4524_base
from p4538_queue import *
from p4538_anchor import *
from p4538_shuffle import *
from p4538_switch import *
from p4538_linked import *
def audit38():
    print(parent.now(),'validate prior snapshots',flush=True)
    q=prior38();roots=[M38,S38,P38,N38,A38,G38,K38,T38,X38,O38,L38,D38,Q38]
    stamps={r.name:check38(r) for r in roots}
    for r in roots:
        spec=read(r/'offline_plan.json')
        need(spec['snapshot']==q['snapshot']and spec['design']==q['design']and spec['spec']==SPEC38 and
             all(stamps[k]==v for k,v in spec['inputs'].items()),'stage dependencies')
    sets=readcsv16(M38);sources={v['code']:v for v in readcsv16(S38)}
    need(len(sources)==182 and book(S38)['sources']==paths35()and len(readcsv16(Q38))==35,'provenance')
    ref={v['code']:v for v in readcsv16(U37)}
    for v in sets:
        codes=json.loads(v['codes']);L=[int(ref[k]['explicit'])for k in codes]
        need(L[0]==L[1]and L[2]==L[-1]and not L[0]&L[2]and len(set(codes))==int(v['n']),'groups')
        need({sources[k]['genus']for k in codes}=={v['genus']},'genus')
        need(not all(sources[k]['two']=='True'for k in codes),'two')
    out=[json.loads(v['codes'])for v in sets if v['out']=='True']
    need(len(out)==6 and set.intersection(*map(set,out))=={'SPBR'},'shared')
    m,a,y,g,gi,f=trials38();P=panel28(P38);K=panel28(K38);E=panel28(E34)
    Y=E['obs'][...,:11].astype(float);i,j=a.T
    need(np.array_equal(Y-Y.mean(-1,keepdims=True),E['Y']),'raw')
    diff=Y[i]-Y[j];l,r=np.where(~np.eye(11,dtype=bool))
    Z=diff[...,l]-diff[...,r];win=Z.argmax(-1)
    hit=(l[win]==y[:,None,None,0])&(r[win]==y[:,None,None,1])&((Z.max(-1,keepdims=True)-Z<=1e-7).sum(-1)==1)
    exact=(P['contrast']==y[:,None,None,:]).all(-1)
    need(np.array_equal(exact,hit),'pair 110')
    ids=np.flatnonzero(exact.all((1,2)));hub=book(A38)['hub']
    need(len(ids)==5 and (a[ids]==hub).any(1).all(),'pair anchor')
    for t in ids:
        u=a[t][a[t]!=hub][0];donors=np.setdiff1d(np.flatnonzero(m['gen']==m['gen'][hub]),a[t])
        mu=Y[donors].mean(0)
        for x,expect in [(Y[hub]-mu,True),(mu-Y[u],False)]:
            need(bool(((x.argmax(-1)==8)&(x.argmin(-1)==1)).all())==expect,'partner')
    # Use explicit strict and weak comparisons to the true ordered score for midranks.
    delta=E['Y'][i]-E['Y'][j];s=delta[...,l]-delta[...,r];k=np.arange(len(i))
    goal=(delta[k,:,:,y[:,0]]-delta[k,:,:,y[:,1]])[...,None]
    rank=.5+(s>goal).sum(-1)+.5*(s==goal).sum(-1)
    need(np.array_equal(rank.mean(2),K['contrast']),'midrank')
    tri=panel28(T38);u=tri['noWYDonors'];z=m['gold'][u]
    need(len(u)==324 and np.array_equal(u,np.unique(a[(y<9).all(1)])),'pool')
    for key,V in [('contrast',Y),('residual',Y-panel28(F34)['lexFit'])]:
        top=V[u].max(-1,keepdims=True)-V[u]<=1e-7
        ok=((top.sum(-1)==1)&(top.argmax(-1)==z[:,None,None])).all((1,2))
        need(ok.sum()==panel28(D38)[key][0,0],'individual')
    print(parent.now(),'check all distances and 330 alternatives',flush=True)
    J=panel28(J36);A=J['quartets'];C=J['c'];D=J['d'];G=panel28(G38)
    X=E['Y'].reshape(-1,4,11);data=G['contrast'];flags=G['contrastFlags'][:,:,0]
    for start in range(0,len(A),4096):
        sl=slice(start,start+4096);V=X[A[sl]]
        dist=lambda i,j:np.square(V[:,i]-V[:,j]).sum(-1)
        err=np.stack([dist(0,u)+dist(v,t)for u,v,t in SPLIT38],1)
        need(np.allclose(data[sl]+2*err,((V-V.mean(1,keepdims=True))**2).sum((1,3))[:,None]*4,atol=1.e-8),'SSE identity')
    check=np.unique(np.r_[np.arange(0,len(A),193),45969,np.flatnonzero(flags.all(1))])
    R=X[A[check]];scores=[]
    for h,v,t in SPLIT38:
        M=(R[:,0]-R[:,v])+(R[:,h]-R[:,t])
        scores.append(M[...,l]-M[...,r])
    S=np.concatenate(scores,-1)
    idx=(C[check,None]==l)&(D[check,None]==r)
    good=(S.argmax(-1)==idx.argmax(-1)[:,None])&((S.max(-1,keepdims=True)-S<=EPS38).sum(-1)==1)
    need(np.array_equal(good,flags[check]),'brute assignment')
    # Score against the position of each species, without assuming a favorable ordering.
    colors=m['gold'][A[check]]
    for order in itertools.permutations(range(4)):
        P0=colors[:,order];k0=np.argmax(P0[:,1:]==P0[:,:1],1)
        which=(k0+1)%3+1
        code=k0*121+P0[:,0]*11+P0[np.arange(len(check)),which]
        need(np.array_equal(stable38(R[:,order])==code,good.all(1)),'permutations')
    need(np.allclose(panel28(L38)['stats'][0],[book(X38)['actual'],13,2]),'linked')
    payload=dict(phase=4538,parent=H37,stages=stamps,snapshot=q['snapshot']['model_snapshot'],scope=MODE15,receipt=None,
        code={p.name:file_sha(p)for p in sorted(HERE.glob('p4538_*.py'))},sources=len(sources),pairChecks=len(a),pairHits=ids.tolist(),
        distances=len(A),enumerated330=len(check),permutations=24,quartetHits=np.flatnonzero(flags.all(1)).tolist(),
        limit='Exposed reference labels and outputs, same-node arithmetic, no fresh evaluation, no layer or weight change.')
    dst=R38/'audit.json';emit28(dst,payload);print(parent.now(),file_sha(dst),len(stamps),len(check),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit38()
