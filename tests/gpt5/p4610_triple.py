"""Extension frozen after single-coordinate recovery failed on local probes."""
from p4610_lead import *
@t.no_grad()
def run():
    d=verify('lead1');assert s.tag=='qwen'
    data=read(d/'inputs.json');x,last=inputs([r['ids']for r in data['rows'][:64]]);assert s.W<=data['W']
    old=np.load(d/'micro.npz')
    omit=set(old['tokens'].tolist()+[23502,54647,1552,5874,1877,38,198])
    counts=collections.Counter(v for row in read(P/'p4598/panel.json')['rows'] for v in row['token'])
    chosen=[k for k,c in counts.most_common() if k not in omit][:128];assert len(chosen)==128
    m=s.load('model.embed_tokens.weight',t.tensor(chosen)[:,None]);n=len(m)
    coords=[731,1016,2994]
    led=[];p=[]
    for j in range(20):
        with s.layers(j)as ls:
            l=ls[0]
            if j<6:
                x=s.block(l,x)
                m=s.block(l,m)
            elif j==6:
                a=np.load(d/'b6.npz')
                x,u=s.tapped(l,x)
                assert float(abs(x[:,0]-t.from_numpy(a['orig']).cuda()).max())<.02
                A=x[:,0].clone();h=t.from_numpy(a['knock']).cuda()
                x=x.repeat(3,1,1);b=x[:,0].view(3,64,-1);b.copy_(h[None])
                b[0,:,coords]=A[:,coords];b[1,:,coords[1:]]=A[:,coords[1:]]
                b[2,:,731]=A[:,731];b[2]*=(A.norm(dim=1)/b[2].norm(dim=1))[:,None]
                new,u,o,g,v=step(l,m)
                i=6972
                q=m+o;qr=q.clone();qr[...,731]=0
                norm=l.post_attention_layernorm
                def gu(h):
                    G=h@l.mlp.gate_proj.weight[i];V=h@l.mlp.up_proj.weight[i]
                    return t.stack([G,V,t.nn.functional.silu(G)*V],-1).squeeze(1)
                orig=norm(q);mask=orig.clone();mask[...,731]=0
                res=norm(qr)
                parts=t.stack([gu(orig),gu(mask),gu(res)],1)
                gain=res.norm(dim=-1)/mask.norm(dim=-1)
                ratio=((qr.square().mean(-1)+norm.variance_epsilon)/(q.square().mean(-1)+norm.variance_epsilon)).rsqrt()
                assert float(abs(gain-ratio).max())<.001
                pieces=t.stack([orig*l.mlp.gate_proj.weight[i],orig*l.mlp.up_proj.weight[i]],1).squeeze(2)
                b6=new-u[:,:,i,None]*l.mlp.down_proj.weight[:,i]
                m=b6.repeat(9,1,1).view(9,n,1,-1)
                for arm in range(8):
                    for c,z in enumerate(coords):
                        if arm&(1<<c):m[arm,:,:,z]=new[:,:,z]
                m[8]=new
                m=m.reshape(-1,1,s.H)
                np.savez(s.out/'b6.npz',parts=parts.cpu(),ratio=ratio.cpu(),contrib=pieces.cpu(),tokens=chosen)
            elif j<19:
                for b in x.split(24):b.copy_(s.block(l,b))
                m=s.block(l,m)
            else:
                _,u=s.tapped(l,m)
                np.savez(s.out/'out.npz',unit=u[:,0,11380].view(9,n).cpu(),norm=u[:,0].norm(dim=-1).reshape(9,n).cpu())
            if 6<=j<=18:led.append(m[:,0,coords].view(9,n,3).cpu().numpy())
            if j%3==0:s.log('extra '+str(j),4+5*j)
    np.save(s.out/'path.npy',np.stack(led))
    np.save(s.out/'h19.npy',x.cpu().numpy())
if __name__=='__main__':start(run)
