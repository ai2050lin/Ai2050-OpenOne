"""Offline independent arithmetic paths for P4536. Shared host and previously inspected samples."""
import p4524_base
from p4536_lexicon import *
from p4536_precision import *
def audit36():
    print(parent.now(),'check all sources',flush=True)
    q=prior36();roots=[W36,Q36,M36,F36,N36,S36,V36,J36,P36]
    stages={r.name:check36(r)for r in roots}
    for r in roots:
        v=read(r/'offline_plan.json')
        need(v['snapshot']==q['snapshot']and v['design']==q['design']and all(stages[k]==t for k,t in v['inputs'].items()),'parent')
    need(file_sha(WN36/'wordnet.zip')==WNZIP and file_sha(WN36/'wordnet-license.txt')==WNLIC,'dict')
    lex=readcsv16(W36);by={v['code']:v for v in lex};prior={v['code']:v for v in readcsv16(A35)}
    need(Counter(v['status']for v in lex)==book(W36)['counts'],'tally')
    for r in readcsv16(Q36):
        a,b,k=[prior[r[t]]for t in 'ABC']
        need(a['color']==b['color']!=k['color']and a['genus']==b['genus']==k['genus'],'plant')
        for t in 'ABC':
            code=r[t];need(prior[code]['conservative']=='True'or by[code]['status']=='support','extra')
    m=panel28(M34);e=panel28(E34);p=panel28(M36);n=panel28(N36);s=panel28(S36);u=panel28(F36)
    docs=docs31();U=m['U'];g=m['gen'];f=m['family'];dev=m['dev'];y=m['gold']
    ts=[[set(docs[h]['ids'][docs[h]['start']:docs[h]['pos'][0]+1])for h in v[:,0]]for v in U]
    sel=p['primary'];a=p['triple'][sel];i,j,k=a.T;c=y[i];d=y[k]
    need(not dev[a].any()and not set(f[dev])&set(f[~dev])and (g[a]==g[i,None]).all(),'fold')
    need((c==y[j]).all()and (c!=d).all()and(i<j).all()and len(np.unique(a,axis=0))==len(a),'triple')
    for L in a:
        need(not set.union(*(ts[h][0]for h in L))&set.union(*(ts[h][1]for h in L)),'tokens')
    def gap(Z):
        return np.stack([np.take_along_axis(Z[a],color[:,None,None,None,None],-1)[...,0]for color in [c,d]],0)
    obs=gap(e['obs'].astype(float));X=obs[0]-obs[1]
    need(np.allclose(X,n['X'][sel].transpose(0,3,1,2),rtol=0,atol=1e-11),'raw colors')
    need(np.array_equal((X[:,:2].min(1)>X[:,2]+EPS36).all((1,2)),n['BothOverC'][sel]),'C')
    need(not panel28(B35)['any0'].reshape(-1,4)[a].all((1,2)).any(),'bound')
    P=gap(u['pooled']);P=P[0]-P[1]
    def sorted3(V):
        ix=np.argsort(V,axis=1)
        ok=(np.diff(np.sort(V,axis=1),axis=1)>EPS36).all((1,3))
        return ix,ok
    true,ok=sorted3(X)
    for val,field in [(P,'rank'),(P[:,[1,0,2]],'swappedRank')]:
        order,good=sorted3(val)
        need(np.array_equal(ok&good&(order==true).all((1,3)),s[field][sel]),'rank')
    def change(Z):return Z[:,0]-Z[:,1]
    _,loc=np.unique(np.stack([i,j,d],1),axis=0,return_index=True)
    lab=g[i[loc]];G=np.unique(lab);T=change(X)[loc];O=change(P)[loc]
    def avg(v):return np.stack([v[lab==name].mean(0)for name in G]).mean(0)
    def hits(v):return (((v>EPS36)&(T>EPS36))|((v< -EPS36)&(T< -EPS36))).all(2)
    net=avg(hits(T[:,::-1]))-avg(hits(-T[:,::-1]))
    table=[v for v in readcsv16(S36,'pairs.csv')if v['scope']=='primary'and v['method']=='pooled']
    for field,z in [('item',avg(hits(O))),('mae',avg(np.abs(O-T).mean(2)))]:
        need(np.max(abs(z-[float(v[field])for v in table]))<1e-10,'weight')
    need(abs(float(readcsv16(V36,'pairs.csv')[3]['net'])-net[0])<1e-11,'net')
    print(parent.now(),'withheld groups, ranks and original scores verified',flush=True)
    # Independently demean by loops over training genera. No projector matrix.
    tr=np.flatnonzero(dev);K=panel28(K34);pred=u['centered'];Y=e['Y'];errs=[]
    gram=np.stack([K[key]for key in book(K34)['keys']]).mean(0)
    ids=[np.where(g[tr]==v)[0]for v in set(g[tr])]
    def remove(A):
        out=A.copy()
        for r in ids:out[r]-=A[r].mean(0)
        return out
    for t in [0,1]:
        A=gram[1-t];target=remove(Y[tr,t].reshape(len(tr),-1))
        cov=remove(remove(A[tr]).T).T
        fitted=remove(A.T).T@np.linalg.solve(cov+np.eye(len(tr)),target)
        errs.append(float(abs(fitted.reshape(-1,2,11)-pred[:,t]).max()))
    need(max(errs)<1e-9,'kernel')
    # Rebuild pairwise foil comparison without the vectorized unique-pair table.
    j4=panel28(J36);a4=j4['quartets'];C,D=y[a4[:,0]],y[a4[:,2]]
    links=set(map(tuple,a))
    need(all((w,x,z)in links and(w,x,r)in links and(z,r,w)in links and(z,r,x)in links for w,x,z,r in a4),'quadruples')
    def shared(X,Y):
        t=np.where(X>EPS36,1,np.where(X< -EPS36,-1,0))*np.where(Y>EPS36,1,np.where(Y< -EPS36,-1,0))
        return (t.min(1)>0).astype(int)-(t.max(1)<0)
    score=np.zeros((len(a4),2))
    for x0,x1 in [(0,1),(2,3)]:
        dif=Y[a4[:,x0]]-Y[a4[:,x1]]
        for h in range(11):
            keep=(C!=h)&(D!=h);L=dif[keep];ref=L[...,h]
            for pos,t in enumerate([C,D]if x0==0 else [D,C]):
                v=L[np.arange(len(L)),:,:,t[keep]]-ref
                score[keep,pos]+=shared(v[:,0],v[:,1])
    need(np.allclose(score/18,j4['observed'][:,:2],rtol=0,atol=1e-12),'foil')
    by=defaultdict(lambda:defaultdict(list))
    for name,t,v,r in zip(g[a4[:,0]],C,D,(score[:,0]-score[:,1])/18):by[name][(t,v)].append(r)
    gap4=float(np.mean([np.mean([np.mean(b)for b in group.values()])for group in by.values()]))
    need(abs(float(readcsv16(J36,'pairs.csv')[0]['adv'])-gap4)<1e-10,'four weight')
    info=dict(phase=4536,parent=H35,snapshot=q['snapshot']['model_snapshot'],receipt=None,scope=MODE15,
         stages=stages,code={v.name:file_sha(v)for v in sorted(HERE.glob('p4536_*.py'))},
         triples=len(a),unique=len(loc),net=float(net[0]),centeredError=errs,quartets=len(a4),gap4=gap4,
         limit='Verified local integrity and arithmetic. Same exposed families. Labels remain hypotheses. No model, held-family lockbox, GPU or center access.')
    path=R36/'audit.json';emit28(path,info);print(parent.now(),file_sha(path),len(a),len(a4),errs,gap4,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit36()
