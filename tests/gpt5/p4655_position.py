"""Split the entry skip by equal-size word sets, with a bridge back to the full skip."""
from p4655_swap import *
@t.no_grad()
def run():
    rows,ds=start();p=O53/(s.tag[0]+'3')
    write(s.out/'control.json',{'position':sha(Z5/'position.md')})
    r=[(0,-1,0),(1,-1,0)]+[(a,k,m)for k,_ in windows for a in (0,1) for m in [1,2,3]]
    c=len(r);n=len(ds);write(s.out/'spec.json',r)
    rr=[rows[8*o['a']+test[a]]for o in ds for a,_,_ in r]
    x,last,im=tensors(rr);w=np.load(p/'learn.npz');cal=np.load(p/'cal.npz')
    e,u,d=scale(tuple(t.tensor(w[k],device=C)for k in ['e','u','d']),cal['doses'][cal['pick']])
    mp=mapping(im,t.tensor(w['ids'],device=C),c)
    Y=t.empty((2,len(x),s.W,s.H),device=C)
    chunks=[slice(i*c,(i+1)*c)for i in range(n)]
    with s.layers(0)as (l,):
        for i,a in enumerate(chunks):
            Y[0,a]=s.block(l,x[a]);Y[1,a]=block0(l,x[a]+mp[a]@e[i],u[i:i+1],d[i:i+1])
    del x
    src=t.tensor([1-i for i,_,_ in r],device=C)
    offset=last[:,None]-t.arange(s.W,device=C)
    changed=(offset==2)|(offset==3)
    same=(offset==0)|(offset==1)
    assert ((im.reshape(n,c,-1)!=im.reshape(n,c,-1)[:,src])==changed.reshape(n,c,-1)).all()
    for k in range(1,40):
        if k in [8,14,26]:
            m=t.tensor([j if h==k else 0 for i,h,j in r],device=C)[None,:,None]
            mask=(((m&1)!=0)&changed.reshape(n,c,-1))|(((m&2)!=0)&same.reshape(n,c,-1))
            with s.layers(k)as (l,):
                for i,a in enumerate(chunks):
                    state=Y[:,a]
                    att,_=l.self_attn(hidden_states=l.input_layernorm(state.flatten(0,1)),attention_mask=None,position_ids=None,past_key_values=None,use_cache=False,position_embeddings=s.rot)
                    mid=t.where(mask[i][None,:,:,None],state[:,src],state)+att.reshape_as(state)
                    Y[:,a]=mid+l.mlp(l.post_attention_layernorm(mid.flatten(0,1))).reshape_as(mid)
        else:s.fwd(Y.view(-1,s.W,s.H),k,48)
        if k%4==3:s.log('positions B'+str(k),int(96*(k+1)/40))
    y=arr(s.score(Y.flatten(0,1),last.repeat(2))).reshape(2,n,c,11)
    base=Z5/(s.tag[0]+'3');spec=read(base/'spec.json')
    old=np.load(base/'out.npz')['scores']
    diff=[abs(y[:,:,:2]-old[:,:,:2]).max()]
    for j,(a,h,m)in enumerate(r):
        if m==3:diff.append(abs(y[:,:,j]-old[:,:,spec.index([a,1-a,h,2])]).max())
    np.save(s.out/'scores.npy',y)
    assert np.isfinite(y).all() and max(diff)<.002,diff
    write(s.out/'errors.json',dict(bridge=float(max(diff))))
    s.log(str(float(max(diff))),99)
if __name__=='__main__':launch(run)
