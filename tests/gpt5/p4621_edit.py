from p4621_base import *
def loadData():
    for f,h in read(C/'lock.json')['files'].items():assert sha(ROOT/f)==h
    assert read(C/'lock.json')['time']<read(s.out/'plan.json')['start']
    d=B/'capture1';h=np.load(d/'h19.npy');s.W=w=h.shape[1]
    h=t.from_numpy(np.concatenate([h,np.load(C/'kernel1/q7.npy')])).cuda()
    D=t.from_numpy(np.load(d/'grad.npy')).cuda().view(-1,w,s.H)
    rope=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()
    s.rot=rope(h,t.arange(w,device='cuda')[None])
    X=t.empty((len(h),w,17408),device='cuda')
    with s.layers(19)as ls:
        for j in range(0,len(h),32):
            sl=slice(j,j+32)
            y,a=s.tapped(ls[0],h[sl])
            X[sl]=a;h[sl]=y
    return X,D,h
@t.no_grad()
def run(rr):
    X,D,h=loadData()
    s.log('tapped',3)
    f=np.load(C/'edits.npz');W=f['weights'];queries=f['queries']
    mapping=np.load(C/'kernel1/bank.npz')['rows']
    lens=np.array([len(a['ids'])-1 for a in rr[:612]+rr[852:1464]])
    out=t.empty((51,2,96,s.W,s.H),device='cpu');lengths=[]
    norms=[]
    for z,i in enumerate(test):
        local=np.r_[12*z:12*z+12,612+12*z:612+12*z+12]
        outside=612+queries[z];idx=np.r_[local,outside]
        a=X[idx].flatten(0,1)
        for r in [0,1]:
            lengths.extend(lens[np.r_[outside,local,idx]])
            for m,sl,dst in [(0,slice(24,48),slice(0,24)),(1,slice(0,24),slice(24,48)),(2,slice(0,48),slice(48,96))]:
                weight=W[m,z,r];nz=np.flatnonzero(weight)
                if m==1:assert (nz%4<2).all()
                d=D[nz]*t.tensor(weight[nz],device='cuda',dtype=t.float32)[:,None,None]
                dw=d.flatten(0,1).T@X[mapping[nz]].flatten(0,1)
                norms.append(float(dw.double().norm()))
                change=F.linear(a.view(48,s.W,-1)[sl],dw)
                out[z,r,dst].copy_(h[idx[sl]]+change)
                del change,dw,d
        if z%5==0:s.log('dense '+str(i),4+z//5)
    x0=h.cpu()
    del X,D,h,a
    t.cuda.empty_cache()
    x=out.view(-1,s.W,s.H).cuda();del out
    base=x0.cuda();del x0
    t.cuda.empty_cache()
    for j in range(20,40):
        with s.layers(j)as ls:
            for u in (x,base):
                for sl in u.split(36):sl.copy_(s.block(ls[0],sl))
        del ls,sl,u
        t.cuda.empty_cache()
        s.log('suffix B'+str(j),15+int((j-19)*4.1))
    y=s.score(x,t.tensor(lengths,device='cuda')).view(51,2,96,13).cpu().numpy()
    b=s.score(base,t.tensor(lens,device='cuda')).cpu().numpy()
    np.savez(s.out/'scores.npz',y=y,b=b,norm=np.reshape(norms,(51,2,3)))
    natural=np.load(B/'edit2/scores.npy')[0].reshape(51,2,12,13).transpose(1,0,2,3).reshape(1224,13)
    err=float(abs(b-natural).max())
    write(s.out/'audit.json',dict(replay=err,lock=sha(C/'lock.json')))
    assert err<.002 and np.isfinite(y).all()
if __name__=='__main__':start21(run)
