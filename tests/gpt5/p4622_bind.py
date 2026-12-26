from p4622_base import *
def run():
    with t.no_grad():
        for k,h in read(U/'names-lock.json').items():assert sha(U/k)==h
        rr=read(U/'names.json')
        f=valid('bank1');ac=np.load(f/'full.npz')
        X,D,h=source5();del h
        ii=np.arange(612).reshape(51,12)[:,:4].flatten()
        qq=read(U/'rows.json')
        x,last=engine.inputs([r['ids']for r in rr]+[qq[j]['ids']for j in ii]+[[0]*28])
        x=x[:-1];last=last[:-1]
        assert s.W==28
        for j in range(19):
            s.fwd(x,j,36)
            if j%3==0:s.log('names B%d'%j,1+j//2)
        T,h=tap(x)
        x=h[:204].clone();cache=fwd(x,True,12,.45)
        tokens,lab=np.unique(np.array([[r['positive'],r['negative']]for r in rr]),return_inverse=True)
        lab=lab.reshape(408,2)
        head=s.load('lm_head.weight',tokens.tolist())
        def score(a,k):return s.net.model.norm(a[t.arange(len(a),device='cuda'),k])@head.T
    d=backward(x,last[:204],np.arange(204),lab[:204],cache,22,5,score)
    with t.no_grad():
        bank=t.from_numpy(np.load(f/'grad.npy')).cuda()
        other=ac['labels'].reshape(204,10,2)[:,:,1]
        def pick(k):return bank[t.arange(204),np.argmax(other==k[:,None],1)]*t.tensor((other==k[:,None]).any(1),device='cuda')[:,None,None]
        purple=pick(g[test].repeat(4))-pick(np.full(204,7))
        del bank
        wc=np.load(C/'edits.npz')['weights'][1]
        # 8 naming inputs, 4 colour-only probes and 4 edits x 4 colours probes per association condition.
        out=t.empty((51,3,28,s.W,s.H),device='cpu')
        indices=[];coef=[];logs=[]
        for z in range(51):
            ix=4*z+np.arange(4)
            col=408+ix;ids=np.r_[ix,204+ix,col]
            indices.append(np.r_[ids,np.tile(col,4)])
            K=gram(T[ix],d[ix],T[ix],d[ix]).cpu().numpy()
            w=np.linalg.pinv(K,hermitian=True,rcond=1e-6)@np.full(4,5.)
            w/=max(1.,np.sqrt(w@K@w))
            coef.append(w)
            A=(d[ix]*t.tensor(w,dtype=t.float32,device='cuda')[:,None,None]).flatten(0,1).T@T[ix].flatten(0,1)
            norm=float(A.double().norm())
            assert norm<1.002
            change=F.linear(T[ids],A)
            for m,sign in enumerate([0,1,-1]):
                out[z,m,:12].copy_(h[ids]+sign*change)
            for c,r in np.ndindex(2,2):
                if c==0:
                    a=weight(wc[z,r],X,D)
                    assert all(v%4<2 and v//28==z for v in np.flatnonzero(wc[z,r]))
                else:
                    a=purple[ix[r]].T@X[12*z+r]
                    n=float(a.double().norm());a*=min(6/n**2,2/n)
                dy=F.linear(T[col],a)
                j=12+c*8+r*4
                for m,sign in enumerate([0,1,-1]):out[z,m,j:j+4].copy_(h[col]+sign*change[8:]+dy)
                logs.append([norm,float(a.double().norm()),float((A*a).sum(dtype=t.float64))])
                del a
            del A
            if z%5==0:s.log('teach '+str(z),48+z//5)
        del X,D,d,h,T,x,purple
        t.cuda.empty_cache()
        z0=out.flatten(0,2).cuda();del out
        fwd(z0,False,59,1.95)
        end=last[np.stack(indices)].repeat_interleave(3,0).flatten()
        v=s.score(z0,end).reshape(51,3,28,13).cpu().numpy()
        ll=score(z0,end).reshape(51,3,28,-1)[:,:,:8].cpu().numpy()
        names=lab.reshape(2,51,4,2).transpose(1,0,2,3).reshape(51,8,2)
        named=np.take_along_axis(ll,names[:,None],-1)
        assert np.isfinite(named).all()and np.isfinite(v).all()
        testfile=valid('test1')
        ref=np.load(testfile/'test.npz')['base'][ii].reshape(51,4,13)
        err=float(abs(v[:,0,8:12]-ref).max());print('replay',err);assert err<.002
        np.savez(s.out/'learn.npz',score=v,named=named,gram=np.reshape(logs,(51,2,2,3)),coef=coef)
        write(s.out/'audit.json',dict(replay=err,plan=sha(U/'names-lock.json')))
if __name__=='__main__':start(run)
