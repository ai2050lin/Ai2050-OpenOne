from p4622_base import *
def run():
    with t.no_grad():
        X,D,h=source5();del h
        rr=read(C/'q10.json')
        idx=np.arange(612).reshape(51,12)[:,:4].flatten()
        x,last=engine.inputs([rr[k]['ids']for k in idx]+[[0]*28]);x=x[:-1];last=last[:-1]
        for j in range(19):
            s.fwd(x,j,40)
            if j%4==0:s.log('q10 B%d'%j,1+j//2)
        T,h=tap(x)
        W=np.load(C/'match.npz')['W']
        n5=[];dx=[];base=[];mask=[]
        for z,r in np.ndindex(51,2):
            a=weight(W[0,z,r],X,D)
            diff=weight(W[1,z,r],X,D)-a
            for m in [r,r+2]:
                i=z*4+m;k=idx[i]
                row=rr[k];ma=(np.arange(s.W)>=row['start'])&(np.arange(s.W)<row['end']);mask.append(ma)
                assert (T[i,ma]-X[k,ma]).abs().max()<.002
                n5.append((F.linear(X[k],diff)*D[z*28+m]).sum(1))
                base.append(F.linear(T[i],a));dx.append(F.linear(T[i],diff))
            if z%10==0 and r==0:s.log('edit '+str(z),11+z//6)
        p=np.arange(204).reshape(51,4)[:,[0,2,1,3]].flatten()
        n5=t.stack(n5);dx=t.stack(dx);b=h[p]+t.stack(base);base0=h[p]
        del X,D,h,T,a,diff,base
        t.cuda.empty_cache()
        # Include two intermediate points without backpropagating through them.
        u=t.cat([base0,b,b+.1*dx,b+.5*dx])
        cache=fwd(u,True,20,1.4)
        last=last[p].repeat(4)
        score=s.score(u,last).view(4,204,13).cpu().numpy()
        old=np.load(C/'verify1/q10.npz')
        gold=np.stack([old['base'][idx[p]],np.array([old['score'][0,z,r,m]for z,r in np.ndindex(51,2)for m in [r,r+2]])])
        replay=float(abs(gold-score[:2]).max());print('replay',replay);assert replay<.002
        lab=np.stack([new[test],g[test]],1).repeat(4,0)
    grad=backward(u,last,np.arange(408),np.tile(lab,(2,1)),cache,50,9).reshape(2,204,s.W,s.H)
    deriv=(grad*dx).sum(-1)
    actual=np.array([old['score'][1,z,r,m]for z,r in np.ndindex(51,2)for m in [r,r+2]])
    np.savez(s.out/'drift.npz',parts=t.cat([n5[None],deriv]).cpu().numpy(),mask=mask,y=np.concatenate([score,actual[None]]),lab=lab)
    write(s.out/'audit.json',dict(replay=replay))
if __name__=='__main__':start(run)
