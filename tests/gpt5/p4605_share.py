from p4605_base import *
@t.no_grad()
def shared(p,d):
    doc,log,ids,x,score,group,block=setup62(p,d)
    sel,pairs,z,ix,train,far=ids5()
    routeix=np.r_[train,ix.reshape(-1,16)[:,12:].ravel()]
    rows=np.unique(np.r_[train,ix,far]);selrow=np.searchsorted(rows,ix);rt=np.searchsorted(rows,routeix)
    info=meta([doc['rows'][i]for i in routeix])
    ne=get64()[1]['neutral'];mask=meta(ne)[0];net=free(block)['net']
    emb=net.load('model.embed_tokens')
    u=emb(t.tensor([r['ids']+[0]*(33-len(r['ids']))for r in ne],device='cuda')).float()
    emb.to_empty(device='meta')
    x=t.cat([u,x[rows]],0);del u
    np.save(d/'x0.npy',x[len(ne):][rt].cpu().numpy())
    for lo in (0,4):
        with group(lo,min(lo+4,7))as L:
            for h in x.split(16):
                for l in L:h.copy_(block(l,h))
            del l,h
        del L;log('prefix',1+lo//4,10)
    def factor(X):
        old=np.load(O/'assoc2/local/assoc.npz')
        V=t.as_tensor(old['value'][:,1],device='cuda').double()
        A=t.as_tensor(old['key'],device='cuda').double()
        label=t.tensor([0.,1.,0.,-1.],device='cuda',dtype=t.double)
        out={};store={}
        X=X.double().reshape(101,2,4,-1)
        for size in (1,8,32,101):
            chunks=[np.arange(101)] if size==101 else np.split(sel,32//size)
            keys=['sum','joint','matched']
            vals={k:[] for k in keys};geo=[]
            for ix0 in chunks:
                tr=X[ix0,0].flatten(0,1)
                B=V[ix0]
                ref=B[:,None,:]*label[None,:,None]
                joint=t.linalg.solve(tr@tr.T,t.kron(t.eye(size,device='cuda',dtype=t.double),label[:,None])).T@tr
                norm=lambda a: ((a@a.T)*(B@B.T)).sum().sqrt()
                src=A[ix0]
                frac=norm(src)/norm(joint)
                geo.append([float(norm(src)),float(norm(joint)),float(t.linalg.cond(tr@tr.T))])
                for k,a in zip(keys,[src,joint,joint*frac]):
                    y=(X[ix0]@a.T)@B
                    error=(y-ref[:,None]).square().sum((-1,-2))/ref.square().sum((-1,-2))[:,None]
                    vals[k].append(error.cpu().numpy())
                    if size==101:
                        store[k]=a.float().cpu().numpy()
                        if k=='joint':
                            need(float(error[:,0].max())<1e-9,'joint solve')
                            final=a.float(),B.float()
                            sv=t.linalg.svdvals(t.linalg.qr(B.T,mode='reduced').R@t.linalg.qr(a.T,mode='reduced').R.T)
                            store['spectrum']=sv.cpu().numpy()
            errs={k:np.concatenate(v,axis=0)[sel if size==101 else slice(None)]for k,v in vals.items()}
            out[str(size)]=dict(error={k:e.mean(0).tolist()for k,e in errs.items()},geo=geo,perPair={k:v.tolist()for k,v in errs.items()})
        np.savez(d/'params.npz',**store,V=V.float().cpu().numpy(),X=X.float().cpu().numpy())
        save(d/'load.json',out);return final
    with group(7,8)as L:
        xx=[]
        for i in range(0,len(ne),16):
            sl=slice(i,i+16 if i+16<=len(ne)else len(ne));taps=[]
            block(L[0],x[sl],taps=taps);xx.append(pool(taps[-1][0],mask[sl]))
        a,v=factor(t.cat(xx));del xx
        new=[];old=[];neg=[];dev=[]
        for i,h in enumerate(x[len(ne):].split(16)):
            taps=[];y=block(L[0],h,taps=taps);w=taps[-1][0]
            b0=(w@a.T)@v
            if not i:dev.append(float((w@(a.T@v)-b0).abs().max()))
            old.append(y);new.append(y+b0);neg.append(y-b0)
        del h,y,w,b0,taps
    del L,x;need(max(dev)<.0005,'dense')
    x=t.cat([t.cat(old)[rt],t.cat(new),t.cat(neg)[selrow]]);del old,new,neg
    m=len(rt);n=len(rows)
    np.save(d/'x8.npy',t.stack([x[:m],x[m+rt]]).cpu().numpy())
    log('joint',3,10)
    for lo in range(8,19,3):
        with group(lo,min(lo+3,19))as L:
            for h in x.split(16):
                for l in L:h.copy_(block(l,h))
            del l,h
        del L;log('forward '+str(lo),4+(lo-8)//3,10)
    baseline=np.load(G/'h19.npy',mmap_mode='r')
    err=float(abs(x[:m].cpu().numpy()-baseline[routeix]).max())
    need(err<.0005,'replay')
    np.save(d/'plus.npy',x[m:m+n].cpu().numpy())
    np.save(d/'minus.npy',x[m+n:].cpu().numpy())
    np.savez(d/'ix.npz',rows=rows,route=routeix)
    save(d/'check.json',dict(dense=dev,hs19=err));log('saved',10,10)
if __name__=='__main__':launch5(sys.argv[-1],shared,panel=sha(U/'panel.json'))
