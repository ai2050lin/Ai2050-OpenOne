from p4610_base import *
import collections
# All interventions only at the first position. Separate write coordinates vs post-block residual.
def step(l,x):
    h=l.input_layernorm(x)
    q=l.self_attn
    z=u=None
    def hook(mod,args,out):hold.append(out)
    hold=[]
    obs=[mod.register_forward_hook(hook) for mod in (q.o_proj,l.mlp.gate_proj,l.mlp.up_proj)]
    try:y,u=s.tapped(l,x)
    finally:
        for f in obs:f.remove()
    return y,u,*hold
def orth(v,h):
    # Rotate each original boost, keep it orthogonal to both intended direction and post-KO state.
    a=h.clone();a[...,731]=0
    r=t.randn_like(h);r[...,731]=0
    r-=a*((a*r).sum(-1)/a.square().sum(-1).clamp_min(1e-12))[...,None]
    return r*(v.abs()/r.norm(dim=-1))[...,None]
def local(L,x,j,ledger):
    n=x.shape[1];H=s.H
    y,u,o,g,v=step(L,x.flatten(0,1))
    def split(a):return a.view(len(x),n,3,-1)
    y,u,o,g,v=map(split,(y,u,o,g,v))
    m=y-x-o
    # analytic: attention has exactly one visible value
    a=L.self_attn
    vv=a.v_proj(L.input_layernorm(x[0,:,0])).view(n,8,128).repeat_interleave(5,1).reshape(n,-1)
    err=float((a.o_proj(vv)-o[0,:,0]).abs().max())
    ledger['single'].append(err)
    if j<=5:
        y[[1,3,4],:,0,731]-=o[[1,3,4],:,0,731]
        y[[2,3,4],:,0,731]-=m[[2,3,4],:,0,731]
    if j==5:
        y[4,:,0,731]=y[0,:,0,731]
        y[5,:,0,731]=0
    if j==6:
        i=6972
        col=L.mlp.down_proj.weight[:,i]
        base=L.post_attention_layernorm(x[0,:,0]+o[0,:,0])
        G=base[:,731]*L.mlp.gate_proj.weight[i,731]
        V=base[:,731]*L.mlp.up_proj.weight[i,731]
        p=g[0,:,0,i];q=v[0,:,0,i]
        ledger['branches']=t.stack([p,q,G,V],1).cpu().numpy()
        for arm,prod in [(6,t.nn.functional.silu(p-G)*q),(7,t.nn.functional.silu(p)*(q-V)),(8,t.nn.functional.silu(p-G)*(q-V))]:
            y[arm,:,0]+=(prod-u[arm,:,0,i])[:,None]*col
            u[arm,:,0,i]=prod
        y[9:12,:,0]-=u[9:12,:,0,i,None]*col
        u[9:12,:,0,i]=0
        y[10,:,0,731]=y[0,:,0,731]
        y[11,:,0]+=orth(y[0,:,0,731]-y[9,:,0,731],y[9,:,0])
    ledger['track'].append(t.stack([x[...,731],o[...,731],m[...,731],y[...,731],y.norm(dim=-1),g[...,6972],v[...,6972],u[...,6972],u[...,11380],u.norm(dim=-1)],-1).cpu().numpy())
    return y
def main_step(l,j,x):
    if j not in (6,19):return s.block(l,x)
    return s.tapped(l,x)
def rows():
    doc=read(R/'qwen.json')
    add=pref()[1]
    ar=[dict(r,ids=add+r['ids'],start=r['start']+4,end=r['end']+4)for r in doc['rows']]
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    assert all(tok.encode('Index\nEntry\n'+r['text']).ids==r['ids']for r in ar)
    return ar
def pool3(x,rs):
    return t.stack([s.pool(x,s.span(rs)),x[t.arange(len(x)),[r['end']-1 for r in rs]],x[t.arange(len(x)),[len(r['ids'])-1 for r in rs]]],1)
@t.no_grad()
def run():
    assert s.tag=='qwen'
    verify('trace1')
    rr=rows();sel=[r for i,r in enumerate(rr) if i%16 in [0,6]]+rr[24*16:]
    x,last=inputs([r['ids']for r in sel])
    orig=x.clone();e0=pool3(x[64:],sel[64:]).cpu().numpy()
    old=read(P/'p4598/panel.json')['rows']
    counts=collections.Counter(v for row in old for v in row['token'])
    chosen=[k for k,c in counts.most_common() if k not in [23502,54647,1552,5874,1877,38,198]][:128]
    ids=t.tensor([[i,198,i]for i in chosen]);micro=s.load('model.embed_tokens.weight',ids)[None].expand(12,-1,-1,-1).clone()
    led=dict(tokens=chosen,single=[],track=[])
    acts=[]
    for j in range(20):
        with s.layers(j)as ls:
            l=ls[0]
            micro=local(l,micro,j,led)
            if j==19:break
            if j==6:
                y=[];terms=[]
                for z in x.split(24):
                    h,u=s.tapped(l,z);y.append(h);terms.append(u[:,0].clone())
                x=t.cat(y);a=t.cat(terms)[:64]
                prim=x[:64].clone()
                boost=a[:,6972,None]*l.mlp.down_proj.weight[:,6972]
                dec=prim.clone();dec[:,0]-=boost
                rescue=dec.clone();rescue[:,0,731]=prim[:,0,731]
                random=dec.clone();random[:,0]+=orth(boost[:,731],dec[:,0])
                control=prim.clone();control[:,0]-=a[:,17,None]*l.mlp.down_proj.weight[:,17]
                x=t.cat([prim,dec,rescue,random,control,x[64:]])
                np.savez(s.out/'b6.npz',orig=prim[:,0].cpu(),knock=dec[:,0].cpu(),boost=boost.cpu(),u=a.cpu())
                del prim,dec,rescue,random,control,y,terms,z
            else:
                for v in x.split(24):v.copy_(s.block(l,v))
            if j==7:np.savez(s.out/'early.npz',x0=e0,x8=pool3(x[-128:],sel[64:]).cpu().numpy())
            acts.append(x[:,0,731].cpu().numpy()[:64])
            if j%2==0:s.log('track '+str(j),6+4*j)
    assert max(led['single'])<.002,max(led['single'])
    np.savez(s.out/'micro.npz',**led)
    np.save(s.out/'h19.npy',x.cpu().numpy())
    write(s.out/'inputs.json',dict(arms=['base','knock','rescue','random','control'],rows=sel,first=pref()[1],W=s.W))
if __name__=='__main__':start(run)
