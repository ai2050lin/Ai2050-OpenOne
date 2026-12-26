from p4615_causal import *
import p4615_causal as cc
@t.no_grad()
def run(rr,last,loc,x):
    for k,h in read(T/'locked.json')['hashes'].items():assert sha(ROOT/k)==h
    G=read(T/'groups.json')
    sel=[0,1,2,4,5,6,7,9,10,11,12,13,14,15,16]
    keep=[i for i,r in enumerate(rr)if r['pair']>=12]
    assert len(keep)==160
    ids=t.tensor([rr[i]['pair']for i in keep],device='cuda')
    loc=loc[keep];last=last[keep];x=x[keep]
    s.fwd(x,7)
    x=x[None].repeat(N,1,1,1)
    a,b=factors()
    write(s.out/'design.json',dict(ids=keep,arms=[arms[i] for i in sel],lock=sha(T/'locked.json'),protocol=sha(T/'joint.md')))
    for j in range(8,20):
        with s.layers(j)as ls:
            if j==19:
                Y=t.empty(len(sel),len(keep),2,s.W,s.H,device='cuda')
            for i in range(0,len(keep),4):
                sl=slice(i,i+4)
                hold=[]
                if j==19:handle=ls[0].mlp.down_proj.register_forward_pre_hook(lambda m,args:hold.append(args[0]))
                try:z=group(ls[0],x[:,sl],j,loc[sl],last[sl],G[str(j)])
                finally:
                    if j==19:handle.remove()
                if j==19:
                    u=hold[0].view(N,4,s.W,-1)[sel]
                    Y[:,sl]=z[sel,:,None]+(u[:,:,None]@a[ids[sl]].transpose(-1,-2))@b[ids[sl]]
                    del u
                else:x[:,sl]=z
                del hold,z
        s.log('B'+str(j),3+4*(j-7))
    del x
    x=Y.flatten(0,2)
    for j in range(20,40):
        s.fwd(x,j,48)
        if j%2:s.log('B'+str(j),52+(j-20)*2)
    y=s.score(x,last.repeat_interleave(2).repeat(len(sel))).view(len(sel),2,20,4,2,11).cpu().numpy()
    b=np.load(B/'test1/obs.npz')['scores'][:,12:,:,1:]
    err=float(abs(y[0]-b).max())
    np.save(s.out/'scores.npy',y)
    write(s.out/'check.json',dict(err=err))
    assert err<.002 and np.isfinite(y).all()
if __name__=='__main__':launch(run)
