from p4621_base import *
from p4621_edit import loadData
@t.no_grad()
def run(rr):
    X,D,h=loadData();W=np.load(C/'edits.npz')['weights'][0]
    mask=s.span(rr[:612]).unsqueeze(-1)
    mapping=np.load(C/'kernel1/bank.npz')['rows']
    base=h[:612].clone();delta=t.zeros_like(base)
    for z in range(51):
        for r in range(2):
            ids=np.arange(12*z+r,12*z+12,2)
            c=W[z,r];nz=np.flatnonzero(c)
            d=D[nz]*t.tensor(c[nz],device='cuda',dtype=t.float32)[:,None,None]
            dx=(X[ids].flatten(0,1)@X[mapping[nz]].flatten(0,1).T)@d.flatten(0,1)
            delta[ids]=.1*dx.view(6,s.W,s.H)*mask[ids]
        if not z%10:s.log('micro '+str(z),1+z//5)
    expected=(D*delta[mapping]).sum((1,2)).view(51,7,4)
    np.save(s.out/'expected.npy',expected.cpu().numpy())
    del X,h,D,d
    t.cuda.empty_cache()
    x=(base+delta).unsqueeze(0).repeat(8,1,1,1);x[0]=base
    del delta,base
    for j in range(20,40):
        with s.layers(j)as ls:
            l=ls[0]
            if j<32:
                modules=[(l.mlp,[2,7]if j<26 else[3]),(l.self_attn.v_proj,[4]if j<26 else[5,7])]
                if j>=26:modules.append((l.self_attn.k_proj,[6]))
                for off in range(0,612,6):
                    sl=slice(off,off+6)
                    def hook(ids):
                        def replace(module,args,y):
                            u=y.view(8,6,s.W,-1)
                            u[ids]=t.where(mask[sl],u[:1],u[ids])
                            return y
                        return replace
                    hooks=[mod.register_forward_hook(hook(ids))for mod,ids in modules]
                    try:x[:,sl].copy_(s.block(l,x[:,sl].flatten(0,1)).view_as(x[:,sl]))
                    finally:
                        for hk in hooks:hk.remove()
            else:
                for batch in x.flatten(0,1).split(48):batch.copy_(s.block(l,batch))
        s.log('clamp B'+str(j),12+int(4.3*(j-19)))
    last=t.tensor([len(r['ids'])-1 for r in rr[:612]],device='cuda')
    y=s.score(x.flatten(0,1),last.repeat(8)).view(8,612,13).cpu().numpy()
    err=float(abs(y[0]-np.load(B/'capture1/base.npy')[:612]).max())
    np.save(s.out/'scores.npy',y);write(s.out/'audit.json',dict(replay=err))
    assert err<.002 and np.isfinite(y).all()
if __name__=='__main__':start21(run)
