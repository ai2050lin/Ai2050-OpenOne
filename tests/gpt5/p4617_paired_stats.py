from p4617_address import margin
from p4617_metrics import *
def run():
    check_write(J,1<<23)
    k=np.load(J/'capture2/kernel.npy')
    f=np.load(data('paired1')/'edit.npz')
    y=f['scores'].astype(float)
    g0=margin(y[:,:,0])-margin(base17[:,:4])
    ans=margin(y[:,:,1:])-margin(f['base'].astype(float))[:,None,:]
    a=np.load(J/'address.npz')
    rate=f['rate']
    pred=(k[:,:4,4:]-k[:,[1,0,3,2],4:])*rate[:,:,None]
    norm2=np.diagonal(k,axis1=1,axis2=2)[:,:4]
    c=k[:,np.arange(4),np.arange(4)^1]
    normErr=abs(rate**2*(norm2+norm2[:,[1,0,3,2]]-2*c)-4/norm2).max()
    assert normErr<1e-9
    win=y.argmax(-1)
    out={'maxNormErr':float(normErr)}
    for b in range(2):
        j=slice(b*2,b*2+2)
        def order(x):return np.stack([x[:,i,[i^2,i^3]]for i in range(2*b,2*b+2)],1)
        score=order(ans)
        gaps=score[...,0]-score[...,1]
        old=a['advantage'][:,b,:,1];oldgain=a['train'][:,j]
        wr=order(win[:,:,1:])
        exp=order(pred);eg=exp[...,0]-exp[...,1]
        assert np.allclose(eg[:,0]/rate[:,2*b],eg[:,1]/rate[:,2*b+1])
        out[b]={}
        for s,idx in strata17().items():
            def bci(x):return ci(x[idx].mean(1),idx)
            out[b][s]=dict(positive=int((g0[idx,j]>0).sum()),n=len(idx),teach=bci(g0[:,j]),oldTeach=bci(oldgain),own=bci(score[:,:,0]),neighbor=bci(score[:,:,1]),absNeighbor=bci(abs(score[:,:,1])),gain=bci(gaps),vsOld=bci(gaps-old),
                predicted=int((eg[idx]>0).all(1).sum()),both=int((gaps[idx]>0).all(1).sum()),teacherWins=int((win[idx,j,0]==new[idx,None]).sum()),aliasWins=int((wr[idx,:,0]==new[idx,None]).sum()),
                neighborLoses=int((wr[idx,:,1]!=g[idx,None]).sum()),bothStrict=int(((win[idx,j,0]==new[idx,None])&(wr[idx,:,0]==new[idx,None])&(wr[idx,:,1]==g[idx,None])).all(1).sum()))
        print(b,out[b]['hold'])
    write(J/'paired.json',out)
if __name__=='__main__':run()
