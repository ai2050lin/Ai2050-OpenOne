from p4638_base import *
@t.no_grad()
def run(doc):
    rr=doc['rows'];x,last=inp(rr);n=t.tensor([o['n']for o in rr],device='cuda')
    mask=mask35(rr);feat={}
    for j in range(15):
        if j in [0,8,14]:
            feat['x'+str(j)]=t.stack([s.pool(x,mask),x[t.arange(len(x),device=x.device),n+2],x[t.arange(len(x),device=x.device),last]],1).cpu().numpy()
            with s.layers(28)as ls:
                l=ls[0];v=l.self_attn.v_proj(l.input_layernorm(x))
                np.save(s.out/('proxy%d.npy'%j),aligned(v,n).cpu().numpy())
        if j==14:break
        s.fwd(x,j,32);s.log('early B'+str(j),4+6*(j+1))
    np.savez(s.out/'feat.npz',**feat)
    np.save(s.out/'hs14.npy',x.cpu().numpy())
    write(s.out/'info.json',dict(rows=len(rr),design=sha(L/'design.json')))
if __name__=='__main__':launch(run)
