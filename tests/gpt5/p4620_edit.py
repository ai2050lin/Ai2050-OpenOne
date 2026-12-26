from p4620_geometry import *
from p4620_capture import inputs
@t.no_grad()
def run(rr):
    lock=read(B/'lock.json')
    for k,h in lock['files'].items():assert sha(ROOT/k)==h
    assert lock['time']<read(s.out/'plan.json')['start']
    x,last=inputs(rr,1);w=s.W;rot=s.rot
    for j in range(19):
        s.fwd(x,j,40)
        if j%3==0:s.log('new B'+str(j),1+j)
    files=source()
    coeff=np.load(B/'solver.npz')['coeff'];old=np.load(L/'adapter.npz')['coeff'][2]
    norms=np.load(B/'solver.npz')['norm']
    coeff=np.concatenate([coeff,coeff[:1]*(norms[2]/norms[0])[None,:,:,None]],0)
    out=t.empty((11,51,24,w,s.H),device='cuda')
    prefix=[]
    with s.layers(19)as ls:
        for z,i in enumerate(test):
            h,d,hh,dd=fetch(z,files)
            new=F.pad(x[12*z:12*z+12],(0,0,0,s.W-w))
            y,a=s.tapped(ls[0],t.cat([h,new,hh]))
            y=y[:24,:w];act=a[:24,:w]
            for r in range(4):
                e=rr[12*z+r]['end']
                prefix.append(float(abs(act[12+r,:e]-act[r,:e]).max()))
            out[0,z]=y
            # ΔW=Σ c_i D_iᵀ X_i. Every prompt position sees the same matrix.
            basis=act[:12].reshape(3,4,w,-1)[src].flatten(0,1)
            weights=t.tensor(coeff[:,z].reshape(8,28),device='cuda',dtype=t.float32)
            updates=t.zeros(8,24*w*s.H,device='cuda')
            for off in range(0,28,4):
                part=slice(off,off+4)
                effects=(act.flatten(0,1)@basis[part].transpose(1,2))@d[part]
                updates.addmm_(weights[:,part],effects.flatten(1))
            out[1:9,z]=y+updates.view(8,24,w,s.H)
            raw=(act.flatten(0,1)@a[24:].transpose(1,2))@dd
            prev=t.tensor(old[z],device='cuda',dtype=t.float32)@raw.flatten(1)
            out[9:,z]=y+prev.view(2,24,w,s.H)
            del effects,updates,raw,basis
            if z%5==0:s.log('apply '+str(i),20+z//5)
        attr=s.block(ls[0],F.pad(x[612:],(0,0,0,s.W-w)))[:,:w].contiguous()
    del x,h,d,hh,dd,a,act,ls,prev,y,new
    t.cuda.empty_cache()
    assert max(prefix)<.002
    s.W=w;s.rot=rot
    x=out.flatten(0,2)
    for j in range(20,40):
        with s.layers(j)as ls:
            for batch in x.split(32):batch.copy_(s.block(ls[0],batch))
            for batch in attr.split(32):batch.copy_(s.block(ls[0],batch))
        del ls,batch
        t.cuda.empty_cache()
        s.log('edited B'+str(j),31+int((j-19)*3.35))
    end=np.stack([np.array([len(r['ids'])-1 for r in rr[q:q+612]]).reshape(51,12)for q in (0,852)],1)
    y=s.score(x,t.tensor(end.flatten(),device='cuda').repeat(11)).view(11,51,24,13).cpu().numpy()
    np.save(s.out/'scores.npy',y)
    np.save(s.out/'attr.npy',s.score(attr,last[612:]).cpu().numpy())
    err=float(abs(y[0,:,:12]-np.load(B/'capture1/base.npy')[:612].reshape(51,12,13)).max())
    joint=float(abs(y[9:,:,:8,:11]-np.load(L/'edit1/scores.npy')[5:7,:,4:]).max())
    write(s.out/'audit.json',dict(replay=err,joint=joint,prefix=max(prefix),lock=sha(B/'lock.json')))
    assert max(err,joint)<.002 and np.isfinite(y).all()
if __name__=='__main__':start20(run)
