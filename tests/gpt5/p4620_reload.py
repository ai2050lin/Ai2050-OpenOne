from p4620_save import *
@t.no_grad()
def run(rr):
    d=verified('save2')
    assert read(d/'source.json')['sha']==sha(B/'solver.npz')
    rows=read(d/'test.json')
    x,last=engine.inputs([r['ids'] for r in rows])
    for j in range(19):
        s.fwd(x,j,40)
        if j%3==0:s.log('prefix B'+str(j),1+j)
    out=t.empty((5,*x.shape),device='cuda');norms=[]
    with s.layers(19)as ls:
        w=ls[0].mlp.down_proj.weight
        base=w.clone()
        def emit(index):
            for i in range(0,len(x),40):out[index,i:i+40]=s.block(ls[0],x[i:i+40])
        emit(0)
        for z,i in enumerate(cases):
            a=np.load(d/f'pair{i}.npz')
            X=t.from_numpy(a['X']).cuda()
            for r in range(2):
                v=t.from_numpy(a['D'][r]).cuda().T@X
                norms.append(float(t.linalg.vector_norm(v.double())))
                try:
                    w.copy_(base+v)
                    emit(1+2*z+r)
                finally:w.copy_(base)
                assert t.equal(w,base)
                s.log('apply '+str(i)+' '+str(r),22+z*5+r*2)
                del v
    del x,w,base,ls,X
    t.cuda.empty_cache()
    x=out.flatten(0,1)
    for j in range(20,40):
        s.fwd(x,j,40)
        if j%2:s.log('verify B'+str(j),32+int(3.3*(j-19)))
    y=s.score(x,last.repeat(5)).reshape(5,len(rows),13).cpu().numpy()
    np.save(s.out/'scores.npy',y)
    ref=np.load(B/'edit2/scores.npy');err=[];norm=np.load(B/'solver.npz')['norm'][2,np.array(cases)-50].flatten()
    for z,i in enumerate(cases):
        sl=slice(876+24*z,900+24*z)
        err.append(float(abs(y[[0,1+2*z,2+2*z],sl]-ref[[0,5,6],i-50]).max()))
    dev=float(abs(np.array(norms)-norm).max())
    write(s.out/'audit.json',dict(replay=err,norms=norms,deviation=dev,restored=True))
    assert max(*err,dev)<.002 and np.isfinite(y).all()
if __name__=='__main__':start20(run)
