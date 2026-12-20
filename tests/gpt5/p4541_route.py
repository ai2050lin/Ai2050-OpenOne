"""Paired causal paths, scored by direction and by validated bidirectional outcomes."""
from p4541_source import *
def measured(x,source):
    idx,u,j,tags,starts,ends,tokens=layout(x);z=np.load(source/'patch.npz')
    require(np.array_equal(z['idx'],idx),'layout');v=z['scores'].astype(float)
    require(np.array_equal(v[:,0],v[:,30])and np.array_equal(v[:,0],v[:,31])and np.array_equal(v[:,1],v[:,25]),'equivalent')
    require(np.allclose(v[:,0,:11],x['L'][idx,0],rtol=0,atol=1e-5),'raw replay')
    return idx,np.array(tags),z,v
def run(d,write):
    X=fields('eval');m=X['meta'];idx,tags,z,v=measured(X,DIR/sys.argv[1]/'local')
    H40=np.load(DIR/sys.argv[1]/'local/h40.npy',mmap_mode='r')
    require(np.array_equal(H40[:,1],H40[:,25])and np.array_equal(H40[:,0],H40[:,31])and np.array_equal(H40[:,0],H40[:,30]),'h40')
    L=center(v[:,:,:11]);A=win(L)
    native=np.where(v[:,:,13]>v[:,:,14],v[:,:,11],-1)
    col=np.full_like(native,-1)
    for j,C in enumerate(X['p']['choices']):col[np.isin(native,C)]=j
    g=m['gold'][idx];peer=np.arange(len(idx))^1
    dose=np.stack([z['dose'+str(l)].astype(float) for l in HEAD],2)
    delta=L-L[:,:1]
    actual=L[peer,0]-L[:,0]
    reps=[];score=[];flips=[];transfer=[];record=[]
    # No double counting padding or demonstration pairs. Report two directions jointly.
    for scope in ['primary','same']:
        ix=np.arange(len(tags)*8).reshape(-1,2,2,2)[tags==scope]
        for i in [0,1]:
            for j in [0,1]:
                ab=ix[:,i,j,:];a,b=ab.T
                f=m['family'][idx[a]];gen=m['genus'][idx[a]];agg=group(f,gen)
                require(((g[a]!=g[b])==(scope=='primary')).all(),'gold orientation')
                base=dict(scope=scope,reg=i,order=j,pairs=len(a),genera=len(set(gen)),families=len(set(f)))
                target=delta[ab,1];natural=actual[ab]
                err=lambda q:sq(target-q).mean(1)
                e=err(0);q=err(delta[ab,2]);adj=err(delta[ab,11]);wrong=err(delta[ab,12])
                def ax(v):
                    t=np.arange(len(a))
                    comp=g[b] if scope=='primary'else np.where(g[a]==9,10,9)
                    return np.stack([v[t,e,g[a]]-v[t,e,comp]for e in (0,1)],1)
                for k,key in enumerate(ARMS41):
                    if k in [19,25,26,27,29,30,31]:continue
                    r=dict(**base,arm=key);w=delta[ab,k];loss=err(w)
                    ratios(r,agg,R=(e-loss,e),VsK=(q-loss,e),VsAdj=(adj-loss,e),VsWrong=(wrong-loss,e),
                        fraction=(dot(target,w).mean(1),e),energy=(sq(w).mean(1),e),
                        allR=((sq(natural)-sq(natural-w)).mean(1),sq(natural).mean(1)),
                        allProj=(dot(w,natural).mean(1),sq(natural).mean(1)))
                    r.update(dose=float(np.linalg.norm(dose[ab,k,:,-1],axis=-1).mean()),avgL=float(np.linalg.norm(w,axis=-1).mean()))
                    score.append(r)
                    y=ax(w);toward=y[:,1]-y[:,0]
                    aa=A[ab,0]==g[ab];correct=A[ab,k]==g[ab];match=A[ab,k]==g[ab[:,::-1]]
                    flip=A[ab,k]!=A[ab,0];start=aa.all(1)
                    stats=dict(**base,arm=key,origBoth=int(sum(start)),bothCorrect=int(sum(correct.all(1))),
                        lostAny=int(sum(start&~correct.all(1))),lostBoth=int(sum(start&~correct.any(1))),
                        toPeer=int(sum(match.all(1))),strictSwap=int(sum(start&match.all(1))),firstPeer=int(sum((col[ab,k]==g[ab[:,::-1]]).all(1))),
                        changeA=int(flip[:,0].sum()),changeB=int(flip[:,1].sum()),bothAltered=int(flip.all(1).sum()),
                        bothToward=int(sum((y[:,0]<0)&(y[:,1]>0))),oriA=float(y[:,0].mean()),oriB=float(y[:,1].mean()))
                    ratios(stats,agg,axis=(toward,np.ones(len(a))),toward=((toward>1e-7).astype(float),np.ones(len(a))))
                    flips.append(stats)
                for k,ctrl in [(3,12),(1,28)]:
                    for stage in [0,1]:
                        l=dose[ab,k,:,stage];u=dose[ab,ctrl,:,stage]
                        ok=(np.abs(l-u)<=.05*l+1e-7).all((1,2))&(l>1e-6).all((1,2))
                        r=dict(**base,arm=ARMS41[k],stage=['head','O'][stage],valid=int(ok.sum()))
                        for s1 in [k,ctrl]:r[ARMS41[s1]]=float(1-err(delta[ab,s1])[ok].sum()/e[ok].sum())if ok.any()else ''
                        reps.append(r)
                for k,vv in [('name',L[ab,26]-L[ab,19]),('order',L[ab,27]-L[ab,29]),('crossV',delta[ab^4,3]),('orderV',delta[ab^2,3])]:
                    Y=target if k in ('name','order')else delta[ab,3]
                    r=dict(**base,source=k)
                    ratios(r,agg,R=((sq(Y)-sq(vv-Y)).mean(1),sq(Y).mean(1)),project=(dot(Y,vv).mean(1),sq(Y).mean(1)))
                    transfer.append(r)
                referr=err(delta[ab,3])
                for p0,(u,w)in enumerate(ab):
                    record.append(dict(**base,A=m['code'][idx[u]],B=m['code'][idx[w]],qidA=m['qid'][idx[u]],qidB=m['qid'][idx[w]],
                      colorA=g[u],colorB=g[w],**{k+str(side):int(A[row,ARMS41.index(k)])for k in ['F','heads','K','V','KV','tailV','restV']for side,row in enumerate([u,w])},
                      errV=referr[p0],energy=e[p0]))
    for filename,records in [('paths',score),('behavior',flips),('match',reps),('transport',transfer),('pairs',record)]:check41(d,filename+'.csv',records,write)
    print([(v['arm'],round(v['R'],3),round(v['allR'],3))for v in score if v['scope']=='primary' and v['reg']==v['order']==0])
if __name__=='__main__':
    spec=dict(metrics='Genus-balanced paired both directions. Label usability only scored separately. Natural displacement against full donor model. Anchor examples not population measures. No retuning.')
    cpu(sys.argv[2],plan(spec,['bridge','source','route'],[sys.argv[1]]),run)
