from p4624_base import *
@t.no_grad()
def run():
    phase=sys.argv[3];cal=phase=='cal';assert cal or phase=='test'
    cfg=read(Z/'design.json');rows=cfg['rows']
    ids=cfg['ids'][:16]if cal else cfg['ids'][16:]
    alphas=[0.,.08,.25,.5]if cal else[.08]
    n=len(ids)
    oldrows=panel()
    old=np.load(checked23('learn1')/'h19.npy',mmap_mode='r').reshape(48,32,28,-1)
    newh=np.load(done('capture1')/'h19.npy',mmap_mode='r').reshape(48,16,28,-1)
    h=[];rr=[]
    for i in ids:
        ext=rows[i*16]['ext'];assert ext in ids and ext!=i
        h.append(np.concatenate([old[i,:4],old[i,8:10],newh[i,:4],newh[i,12:],old[i,20:28],newh[ext,:4]]))
        u=oldrows[i]['rows']
        rr.extend(u[:4]+u[8:10]+rows[16*i:16*i+4]+rows[16*i+12:16*i+16]+u[20:28]+rows[16*ext:16*ext+4])
    _,last=engine.inputs([r['ids']for r in rr]+[[0]*28]);del _
    last=last[:-1].view(n,26)[:,6:]
    T,x=tap(t.from_numpy(np.stack(h)).flatten(0,1).cuda())
    T=T.view(n,26,28,-1);x=x.view(n,26,28,-1)
    A=t.from_numpy(np.load(V/'learn1/assoc.npz')['D'][ids]).cuda()
    d=t.from_numpy(np.load(checked23('predict1')/'grad.npy',mmap_mode='r')[ids,8:10]).cuda()
    norms=[];out=[]
    for z,i in enumerate(ids):
        link0=link(A[z],T[z,:4])
        base=x[z,6:];samples=[base]
        g=[link(d[z,j:j+1],T[z,4+j:5+j])for j in range(2)]
        g=[a/a.norm(dtype=t.float64).float() for a in g]
        rho=(g[0]*g[1]).sum(dtype=t.float64)
        for alpha in alphas:
            for j in range(2):
                c=g[j]-alpha*rho*g[1-j]
                c*=.8/c.norm(dtype=t.float64).float()
                w=link0+c
                norms.append([float(c.norm(dtype=t.float64)),float(w.norm(dtype=t.float64)),float(rho)])
                samples.append(base+F.linear(T[z,6:],w))
        out.append(t.cat(samples).cpu());del g,c,w,link0,samples
        if z%4==0:s.log('prepare '+str(z),int(z/n*20)+1)
    del x,T,h,A,d,base
    norms=np.array(norms).reshape(n,len(alphas),2,3)
    assert abs(norms[...,0]-.8).max()<.002
    u=t.cat(out).cuda();del out
    end=last[:,None].expand(-1,1+2*len(alphas),-1).flatten()
    fwd(u,False,21,3.8)
    scores=s.score(u,end).view(n,-1,20,13).cpu().numpy()
    assert np.isfinite(scores).all()
    oldb=np.load(V/'guard1/out.npz')['base'][ids,0,:8]
    err=float(abs(oldb-scores[:,0,8:16]).max());assert err<.002,err
    oldm=np.load(done('edit1')/'result.npz')
    assert float(abs(oldm['y'][:,0]-scores[:,0]).max())<.002
    scores=np.concatenate([oldm['y'][:,:3],scores[:,1:]],1)
    norms=np.concatenate([oldm['norms'][:,:1],norms],1)
    alphas=[0.,.08]
    np.savez(s.out/'result.npz',y=scores,ids=ids,norms=norms,alpha=alphas)
    write(s.out/'check.json',dict(replay=err,selection=None if cal else sha(Z/'selection.json')))
if __name__=='__main__':start24(run)
