from p4622_base import *
def run():
    assert not (U/'cross1').exists()
    with t.no_grad():
        q=read(U/'cross.json');rows=np.array(q['indices'])[:,12:]-612
        ix,inv=np.unique(rows,return_inverse=True);inv=inv.reshape(51,12)
        assert max(ix)<200
        p=np.load(valid('predict1')/'pred.npz')
        X,D,h=source5();del h
        rr=read(L/'rows.json')
        x,last=engine.inputs([rr[i]['ids']for i in ix]+[[0]*28])
        x=x[:-1];last=last[:-1];assert s.W==28
        for j in range(19):
            s.fwd(x,j,40)
            if j%3==0:s.log('q5 B'+str(j),1+j//2)
        T,x=tap(x);cache=fwd(x,True,11,.4)
        y=s.score(x,last).cpu().numpy()[:,:11]
        err=float(abs(y-np.load(L/'capture1/scores.npy')[ix,:11]).max())
        print('q5 held',err)
        assert err<.002
        anchor=y.argmax(1);other=np.array([[k for k in range(11)if k!=j]for j in anchor])
        labels=np.stack([np.repeat(anchor,10),other.flatten()],1)
        d=len(ix)
        xx=X.cpu();dd=D.cpu();del X,D
        t.cuda.empty_cache()
    gr=backward(x,last,np.arange(d).repeat(10),labels,cache,20,12).view(d,10,s.W,s.H)
    with t.no_grad():
        X=xx.cuda();D=dd.cuda();del xx,dd
        w=p['w'];du=np.zeros((2,51,2,12,11))
        for m,z,r in np.ndindex(2,51,2):
            a=weight(w[m,z,r],X,D)
            dx=F.linear(T[inv[z]],a)
            df=(gr[inv[z]]*dx[:,None]).sum((2,3)).cpu().numpy()
            np.put_along_axis(du[m,z,r],other[inv[z]],-df,axis=-1)
            if z%10==0 and r==0:s.log('forecast '+str(z),81+m*9+z//6)
        assert np.isfinite(du).all()
        np.savez(s.out/'scale.npz',y=y[inv],du=du,beta=.52,rows=rows)
        write(s.out/'audit.json',dict(err=err,plan=sha(U/'scale.md')))
if __name__=='__main__':start(run)
