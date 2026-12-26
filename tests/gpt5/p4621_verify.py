from p4621_base import *
from p4621_edit import loadData
@t.no_grad()
def run(prev):
    lock=read(C/'matched.json')
    assert lock['time']<read(s.out/'plan.json')['start']
    for p,h in lock['files'].items():assert sha(ROOT/p)==h
    X,D,h=loadData();X=X[:612].clone();del h
    rr=read(C/'q10.json');x,last=engine.inputs([r['ids']for r in rr])
    w=s.W
    for j in range(19):
        s.fwd(x,j,40)
        if j%3==0:s.log('q10 B'+str(j),1+j)
    v=t.empty((612,w,17408),device='cuda')
    with s.layers(19)as ls:
        for j in range(0,612,32):
            sl=slice(j,j+32);y,a=s.tapped(ls[0],x[sl]);v[sl]=a;x[sl]=y
    prefix=max(float((X[j,:r['end']]-v[j,:r['end']]).abs().max())for j,r in enumerate(rr))
    assert prefix<.002
    f=np.load(C/'match.npz');W=f['W'];mapping=np.load(C/'kernel1/bank.npz')['rows']
    out=t.empty((2,51,2,36,w,s.H),device='cpu')
    indices=[];norm=[]
    for z in range(51):
        ids=np.r_[np.arange(z*12,z*12+12),f['query'][z]]
        indices.append(ids)
        for m,r in np.ndindex(2,2):
            c=W[m,z,r];nz=np.flatnonzero(c)
            d=D[nz]*t.tensor(c[nz],device='cuda',dtype=t.float32)[:,None,None]
            dw=d.flatten(0,1).T@X[mapping[nz]].flatten(0,1)
            norm.append(float(dw.double().norm()))
            out[m,z,r].copy_(x[ids]+F.linear(v[ids],dw))
            del dw,d
        if z%5==0:s.log('q10 dense '+str(z),20+z//5)
    del D,v,X,a,y,ls
    t.cuda.empty_cache()
    z0=out.flatten(0,3).cuda();del out
    for j in range(20,40):
        with s.layers(j)as ls:
            for z in (x,z0):
                for sl in z.split(40):sl.copy_(s.block(ls[0],sl))
        del ls,z,sl
        t.cuda.empty_cache();s.log('q10 B'+str(j),32+int(3.3*(j-19)))
    end=last[t.tensor(np.stack(indices),device='cuda')].repeat_interleave(2,0).flatten().repeat(2)
    score=s.score(z0,end).view(2,51,2,36,13).cpu().numpy()
    b=s.score(x,last).cpu().numpy()
    np.savez(s.out/'q10.npz',score=score,base=b,indices=indices,norm=np.reshape(norm,(51,2,2)))
    write(s.out/'audit.json',dict(prefix=prefix,lock=sha(C/'matched.json')))
    assert np.isfinite(score).all() and np.isfinite(b).all()
if __name__=='__main__':start21(run)
