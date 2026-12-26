"""K/V, attention skip and MLP 2^3 factorial. All donor rows remain natural under the given parameters."""
from p4655_cal import *
windows=[(8,14),(14,26),(26,32)]
def design():
    return [(0,0,-1,0),(1,1,-1,0)]+[(i,1-i,b,m)for b,_ in windows for i in [0,1]for m in range(1,8)]
@t.no_grad()
def run():
    rows,ds=start();p=O53/(s.tag[0]+'3')
    r=design();n=len(ds);c=len(r)
    write(s.out/'spec.json',r)
    rr=[rows[8*o['a']+test[row[0]]]for o in ds for row in r]
    x,last,im=tensors(rr);w=np.load(p/'learn.npz');cal=np.load(p/'cal.npz')
    suffix=(t.arange(s.W,device=C)[None,:]>=(last-4)[:,None])&(t.arange(s.W,device=C)[None,:]<=last[:,None])
    assert (suffix.sum(-1)==5).all()
    e,u,d=scale(tuple(t.tensor(w[k],device=C)for k in ['e','u','d']),cal['doses'][cal['pick']])
    tok=t.tensor(w['ids'],device=C)
    mp=mapping(im,tok,c)
    Y=t.empty((2,len(x),s.W,s.H),device=C)
    chunks=[slice(i*c,(i+1)*c)for i in range(n)]
    with s.layers(0)as (l,):
        for i,a in enumerate(chunks):
            Y[0,a]=s.block(l,x[a]);Y[1,a]=block0(l,x[a]+mp[a]@e[i],u[i:i+1],d[i:i+1])
    del x
    ix=t.tensor([d0[1]for d0 in r],device=C)
    errors=[];hold=[]
    for k in range(1,40):
        if 8<=k<32:
            lo=next(a for a,b in windows if a<=k<b)
            act=t.tensor([[j==lo and bool(m&bit)and(bit!=2 or j==k)for _,_,j,m in r]for bit in (1,2,4)],device=C)
            with s.layers(k)as (l,):
                for i,a in enumerate(chunks):
                    state=Y[:,a].reshape(-1,s.W,s.H)
                    use=act[:,:,None]&suffix[a][None]
                    def sub(v,j):
                        h=v.reshape(2,c,s.W,-1)
                        return t.where(use[j][None,:,:,None],h[:,ix],h).reshape_as(v)
                    hooks=[m.register_forward_hook(lambda mod,args,z:sub(z,0))for m in triple(l)[1:]]
                    try:
                        att,_=l.self_attn(hidden_states=l.input_layernorm(state),attention_mask=None,position_ids=None,past_key_values=None,use_cache=False,position_embeddings=s.rot)
                    finally:
                        for h in hooks:h.remove()
                    mid=sub(state,1)+att
                    out=mid+sub(l.mlp(l.post_attention_layernorm(mid)),2)
                    if i==0 and k==lo:
                        # Natural columns against the original unhooked block.
                        ref=s.block(l,state)
                        errors.append(float((ref.reshape(2,c,s.W,-1)[:,:2]-out.reshape(2,c,s.W,-1)[:,:2]).abs().max()))
                    Y[:,a]=out.reshape(2,c,s.W,s.H)
        else:s.fwd(Y.view(-1,s.W,s.H),k,48)
        if k in [7,13,25,31]:
            # Projection of each endpoint onto the complete same-object change.
            values=Y[:,t.arange(len(rr),device=C),last].reshape(2,n,c,s.H)
            a=values[:,:,[o[0]for o in r]];b=values[:,:,[o[1]for o in r]]
            hold.append(arr(t.stack([((values-a)*(b-a)).sum(-1),(values-a).norm(dim=-1),(b-a).norm(dim=-1)],-1)))
        if k%4==3:s.log('swap B'+str(k),int(96*(k+1)/40))
    res=arr(s.score(Y.flatten(0,1),last.repeat(2))).reshape(2,n,c,11)
    assert np.isfinite(res).all()
    expected=np.load(Z5/(s.tag[0]+'2/scores.npy'))[:,:2]
    errors.append(float(abs(res[0,:,:2]-expected).max()))
    np.savez(s.out/'out.npz',scores=res,progress=hold)
    write(s.out/'errors.json',dict(checks=errors))
    assert max(errors)<.002,errors
    s.log(str(errors),99)
if __name__=='__main__':launch(run)
