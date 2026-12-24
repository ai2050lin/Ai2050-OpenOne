from p4607_verify import *
from p4607_solver import block_diag,minimize
import inspect
def relaxed7(H,s,z,h,y,k,it,step):
    # s ordered as teacher 32, then 128 protected
    T=np.arange(32);P0=np.arange(32,len(s));m=mask7(k,it).astype(float)
    target=fc(s[:32],z[:32]);axes=axes7(h[32:])
    dual=k.startswith('d')
    protect=np.stack([fc(s[32:],a) for a in [z[32:],8-z[32:]]],1)if dual else axes
    L=block_diag([*target[:,None,:],*protect],format='csr')
    C,sd=norm7(L@(L@H).T)
    lam=.0001
    C=(C+C.T)*.5
    A=C[:32,:32]+np.eye(32)*lam
    B=C[32:,:32];E=np.linalg.solve(A,m)
    base=np.sqrt(E@C[:32,:32]@E)
    def delta(r):
        return np.einsum('nij,nj->ni',axes,r[32:,:10]-r[32:,10:])
    want=np.full_like(delta(y),.1);init=delta(s)
    if dual:
        beta=np.linalg.solve(C+np.eye(len(C))*lam,np.r_[m,np.zeros(len(C)-32)])
        nit=0;err=0.
    else:
        slack=(want-init).ravel()/sd[32:]/step
        D=np.linalg.solve(A,B.T)
        M=np.ascontiguousarray(C[32:,32:]-B@D+np.eye(len(B))*lam)
        M=(M+M.T)*.5
        v=np.zeros(len(B));length=base
        for nit in range(1,7):
            q=slack*length-B@E
            def fun(v):
                p=M@v
                return .5*(p@v)-q@v,p-q
            res=minimize(fun,v,method='L-BFGS-B',jac=True,bounds=[(0,None)]*len(v),
                         options=dict(maxiter=600,gtol=2e-8,ftol=1e-13))
            v=res.x;err=float(np.max(abs(np.minimum(v,M@v-q))))
            beta=np.r_[E-D@v,v];new=np.sqrt(beta@C@beta)
            if abs(new-length)<1e-4*length:break
            length=new
    b0=L.T@(beta/sd);coef=b0*(step/np.sqrt(b0@H@b0))
    pred=(H@coef).reshape(-1,10)
    out=init+np.einsum('nij,nj->ni',axes,pred[32:])
    need(np.isfinite(pred).all() and abs(coef@H@coef-step*step)<1e-5,'fit')
    stats=dict(iterations=nit,kkt=err,minMargin=float(out.min()),viol=int((out<want-1e-3).sum()),
               neg=int((out<0).sum()),active=int((abs(beta[32:])>1e-7).sum()),
               predictedGain=float(np.mean(np.sum(pred[:32]*target,1)[m>0])))
    # Same assigned new colour for both members of each pair.
    f=block_diag([*target[:,None,:],*fc(s[32:64],z[32:64])[:,None,:]],format='csr')
    C0,st=norm7(f@(f@H[:640,:640]).T)
    return coef.reshape(-1,10),pred,stats,C0,st

@t.no_grad()
def ablate7(p,d):
    spec=p['design'];sd=V7/'seed1/local';check(sd/'index.json',spec['seed'])
    check(V7/'threshold.md',spec['rule'])
    assert inspect.getsource(solve7).replace('def solve7','def relaxed7').replace('np.maximum(.1,.8*delta(y))','np.full_like(delta(y),.1)').strip()==inspect.getsource(relaxed7).strip()
    doc,log,ids,x,score,group,block=setup62(p,d);del x
    sel,pairs,z,ix,_,_=ids5()
    orig=np.load(SD/'plus.npy',mmap_mode='r');rows=np.load(SD/'ix.npz')['rows']
    full=cuda(orig[np.searchsorted(rows,ix)])
    A=cuda(np.load(LD/'a0.npy',mmap_mode='c')).double()
    gram=t.empty((512*33,N*33),device='cuda',dtype=t.double)
    with group(19,20)as L:
        for i in range(0,512,16):
            taps=[];sl=slice(i,i+16)
            full[sl]=block(L[0],full[sl],taps=taps)
            gram[i*33:(i+16)*33]=taps[-1][0].flatten(0,1).double()@A.T
        del taps
    del L
    K=A@A.T;del A
    y=[];tags=[];stats={};coef={}
    H=np.load(sd/'H.npy');D0=cuda(np.load(sd/'D.npy',mmap_mode='c'))
    h=old7();s=np.load(sd/'s.npy')
    for k,j,label in jobs7()[:8]:
        sub=take7(j);idx=indices7(sub)
        a,l,diag,_,_=relaxed7(H[np.ix_(idx,idx)],s[sub],design6()[1][sub],h[sub],s[sub],k,0,2.4)
        rc=cuda(rows7(sub));delta=t.einsum('ic,cijd->ijd',cuda(a).float(),D0[:,cuda(sub)]).flatten(0,1).double()
        diag['length']=float(((K[rc][:,rc]@delta)*delta).sum().sqrt())
        assert abs(diag['length']/2.4-1)<.001
        stats[label]=diag;coef[label]=a
        u=t.empty_like(full)
        for n in range(0,512,32):
            sl=slice(n,n+32)
            u[sl]=full[sl]+(gram[n*33:(n+32)*33][:,rc]@delta).float().view(32,33,-1)
        tags.append(label);y.append(u.cpu())
        log('floor '+label,len(tags),14)
    del K,D0,gram,u,delta,full
    save(d/'stats.json',stats);np.savez(d/'coef.npz',**coef)
    y=t.cat(y).cuda()
    for lo in range(20,40,4):
        with group(lo,lo+4)as L:
            for a in y.split(16):
                for l in L:a.copy_(block(l,a))
            del l,a
        del L;log('read '+str(lo),9+(lo-20)//4,14)
    r=score(y,cuda(np.tile(ix,len(tags)))).cpu().numpy().reshape(8,512,11)
    need(np.isfinite(r).all(),'score')
    np.savez(d/'scores.npz',**dict(zip(tags,r)));log('done',14,14)
def compute(tag):
    d=ok7(tag);base=ok7('eval1');a=np.load(d/'scores.npz');b0=np.load(base/'scores.npz')
    sel,pairs,z,ix,_,_=ids5();ref=np.load(G/'base.npy')[ix].reshape(32,16,11).argmax(-1)
    pre=np.load(SR/'scores.npz')['right0'][:32]
    result={}
    for mode in ('fraction','flat'):
        parts={}
        for k in ARMS[:4]:
            y=np.stack([(a[k+str(j)]if mode=='flat'else b0[k+str(j)+'0']).reshape(32,16,11)for j in (0,1)])
            r,h,bad=count7(y.argmax(-1),ref,z)
            mask=mask7(k,0);active=h[:,mask];fail=bad[:,mask];q=active.all(-1)&~fail.any(-1)
            r.update(trained=int(active[:,:,0].sum()),trainedHit=int(active.sum()),trainedBad=int(fail.sum()),trainedPair=int(q.all(0).sum()))
            idx=np.flatnonzero(mask);gold=np.array([p['gold']for p in pairs])
            v=np.stack([y[j,:,j*6]-pre[:,j*6]for j in [0,1]],1)
            shift=np.linalg.lstsq((np.eye(11)[z]-np.eye(11)[gold])[idx],v[idx,:,z[idx]]-v[idx,:,gold[idx]],rcond=None)[0].T
            r['uniform']=count7((pre[None]+shift[:,None,None]).argmax(-1),ref,z)[0]
            parts[k]=r
        result[mode]=parts
        print(mode,[[v[a]for a in ['trained','trainedHit','trainedBad','damage','trainedPair']]for v in parts.values()])
    save(V7/(tag+'_score.json'),result)
if __name__=='__main__':
    if len(sys.argv)>2:compute(sys.argv[1])
    else:
        sd=ok7('seed1')
        launch7(sys.argv[1],ablate7,seed=sha(sd/'index.json'),rule=sha(V7/'threshold.md'))
