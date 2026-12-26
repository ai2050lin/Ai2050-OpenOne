from p4622_base import *
@t.no_grad()
def run():
    d=valid('bank1')
    X,D,h=source5();del h
    a=np.load(C/'match.npz');f=np.load(d/'full.npz')
    W=a['W'];q=a['query'];K=np.load(C/'kernel1/bank.npz')['K']
    w=W[0]+.10*(W[1]-W[0])
    norm=lambda x:np.sqrt((x*(x@K)).sum(-1))
    w*= (norm(W[0])/norm(w))[...,None]
    w=np.stack([W[0],w])
    gr=t.from_numpy(np.load(d/'grad.npy')).cuda()
    ids=np.stack([np.r_[z*12+np.arange(4),r[r%12<4]]for z,r in enumerate(q)])
    y=f['y'][:,:11];pos=ids//12*4+ids%4
    assert np.array_equal(f['rows'][pos],ids)
    lab=f['labels'].reshape(204,10,2)[pos]
    du=np.zeros((2,51,2,20,11));nn=np.zeros((2,51,2))
    for z in range(51):
        hold=set(families[q[z]//12+50])
        assert len(hold)==4 and families[test[z]] not in hold
        for m,r in np.ndindex(2,2):
            coeff=w[m,z,r]
            assert not hold&set(families[np.flatnonzero(coeff)//28+50])
            a=weight(coeff,X,D)
            nn[m,z,r]=float(a.double().norm())
            dx=F.linear(X[ids[z]],a)
            df=(gr[pos[z]]*dx[:,None]).sum((2,3)).cpu().numpy()
            np.put_along_axis(du[m,z,r],lab[z,:,:,1],-df,axis=-1)
        if z%4==0:s.log('forecast '+str(z),10+int(z*1.7))
    err=float(abs(nn-norm(w)).max())
    match=float(abs(nn[1]/nn[0]-1).max())
    print('norm',err,match,nn.mean((1,2)))
    assert err<.002 and match<.002 and np.isfinite(du).all()
    np.savez(s.out/'pred.npz',nn=nn,w=w,q=q,ids=ids,y=y[pos],du=du)
    write(s.out/'audit.json',dict(error=err,match=match))
if __name__=='__main__':start(run)
