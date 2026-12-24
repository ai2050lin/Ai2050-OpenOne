"""Replay saved low rank parameters. Arm × edit donor is predetermined per independent copy."""
import p4609_stream as s
from p4609_grad import bank
from p4609_stream import t,np,read,write,sha
@t.no_grad()
def apply():
    d=s.out;w=s.W;h=s.H
    e=s.verify(s.sys.argv[3]);g=s.verify(s.sys.argv[4])
    rc=read(g/'receipt.json')
    assert rc['early']==sha(e/'done.json') and rc['forecast']==sha(g/'predict.npz')
    cfg=[(0,0),(1,1),(2,2),(3,3),(0,1),(2,1)]
    write(d/'inputs.json',dict(grad=sha(g/'done.json'),early=rc['early'],forecast=rc['forecast'],arms=cfg))
    z=bank(e)
    s.init_scores()
    with np.load(g/'factors.npz')as f:a=f['a'];b=f['b']
    y=t.empty(32,len(cfg),2,16,w,h,device='cuda')
    err=[];norm=[];delta=[]
    with s.layers(19)as L:
        for i in range(32):
            aa=t.from_numpy(a[i]).cuda();bb=t.from_numpy(b[i]).cuda()
            ns=((aa@aa.transpose(-1,-2))*(bb@bb.transpose(-1,-2))).sum((-1,-2)).sqrt()
            norm.append(ns.cpu().numpy())
            delta.append((((aa@aa[1].transpose(-1,-2))*(bb@bb[1].transpose(-1,-2))).sum((-1,-2))/ns/ns[1]).cpu().numpy())
            for j in range(4):
                x,u=s.tapped(L[0],t.from_numpy(z[i,j]).cuda())
                if j==0 and i==0:orig=x.clone()
                for c,(rec,don)in enumerate(cfg):
                    if rec!=j:continue
                    update=(u.flatten(0,1)@aa[don].transpose(1,2))@bb[don]
                    y[i,c]=x+update.reshape(2,16,w,h)
                    if i==0:
                        dense=bb[don,0].T@aa[don,0]
                        err.append(float(abs(update[0]-u.flatten(0,1)@dense.T).max()))
                        del dense
            if i%8==0:s.log('update '+str(i),4+i//2)
    assert max(err)<.001,err
    del a,b,x,u,update
    v=y.view(-1,w,h)
    for j in range(20,40):
        with s.layers(j)as L:
            for h0 in v.split(24):h0.copy_(s.block(L[0],h0))
            orig=s.block(L[0],orig)
        s.log('B'+str(j),18+4*(j-20))
    ix=s.last[:,None,None,:].expand(-1,len(cfg),2,-1).reshape(-1)
    effect=s.score(v,ix).cpu().numpy().reshape(32,len(cfg),2,16,11)
    back=float(abs(s.score(orig,s.last[0]).cpu().numpy()-np.load(g/'base.npy')[0,0]).max())
    assert back<.001 and np.isfinite(effect).all(),back
    np.savez(d/'edit.npz',after=effect,norm=norm,align=delta)
    write(d/'check.json',dict(rollback=back,dense=err))
if __name__=='__main__':s.launch(apply)
