from p4610_base import *
@t.no_grad()
def run():
    assert s.tag=='qwen'
    d=verify('lead1');ref=verify('trace1')
    rows=[pref()[2]+s.doc['rows'][i*16+j]['ids']for i in range(32)for j in (0,6)]
    x,last=inputs(rows);s.init_scores()
    with np.load(R/'qg2/factors.npz')as f:a=t.from_numpy(f['a'][:,0]).cuda();b=t.from_numpy(f['b'][:,0]).cuda()
    C=[731,1016,2994];borrow=t.from_numpy(np.load(d/'b6.npz')['boost'][0,C]).cuda()
    for j in range(40):
        if j==6:
            with s.layers(j)as L:
                y,u=s.tapped(L[0],x)
                effect=u[:,0,6972,None]*L[0].mlp.down_proj.weight[:,6972]
                h=y.repeat(6,1,1).view(6,64,s.W,-1)
                h[1:,:,0]-=effect
                h[2,:,0,731]+=effect[:,731]
                h[3,:,0,C]+=effect[:,C]
                h[4,:,0,C]+=borrow
                # Deterministic sign/reflection control. Preserve the large component and total length.
                h[5,:,0,C]+=effect[:,C]*t.tensor([1,-1,-1],device='cuda')
                x=h.flatten(0,1)
        elif j==19:
            with s.layers(j)as L:
                y=t.empty(384,3,s.W,s.H,device='cuda');state=[]
                for i,v in enumerate(x.split(16)):
                    z,w=s.tapped(L[0],v)
                    ix=t.arange(16,device='cuda')//2+i%4*8
                    delta=(w[:,None]@a[ix].transpose(-1,-2))@b[ix]
                    y[16*i:16*i+16,0]=z;y[16*i:16*i+16,1:]=z[:,None]+delta
                    state.append(w[:,0,11380])
                x=y.flatten(0,1)
        else:s.fwd(x,j)
        if j%4==0:s.log('transfer '+str(j),3+2*j)
    scores=s.score(x,last.repeat(6).repeat_interleave(3)).cpu().numpy().reshape(6,32,2,3,11)
    err=float(abs(scores[0,:,:,0]-np.load(ref/'full.npz')['scores'][2]).max())
    assert err<.001 and np.isfinite(scores).all(),err
    np.savez(s.out/'transfer.npz',scores=scores,err=err,state=t.cat(state).cpu().numpy(),borrow=borrow.cpu().numpy())
if __name__=='__main__':start(run)
