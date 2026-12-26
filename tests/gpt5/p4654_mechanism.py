"""Factor-specific sources before and after loading the frozen E+W change."""
from p4654_cross import *
def spec():
    return [(k,k,-1,'')for k in range(4)]+[(0,k,start,mode)for start in (8,26)for k in (1,2,3)
        for mode in (('q','kv','qkv') if k==1 else ('q','k','v','kv','qkv'))]
@t.no_grad()
def run():
    rows,ds=start54();tag=s.tag[0];r=spec();n=len(ds);c=len(r)
    write(s.out/'spec.json',r)
    rr=[rows[o['a']*12+v[0]]for o in ds for v in r]
    x,last,im=tensors(rr)
    m=s.span(rr);sf=(t.arange(s.W,device=C)[None,:]>=(last-4)[:,None])&(t.arange(s.W,device=C)[None,:]<=last[:,None])
    h=O53/(tag+'3')
    w=np.load(h/'learn.npz');cal=np.load(h/'cal.npz')
    e,u,d=scale(tuple(t.tensor(w[k],device=C)for k in ['e','u','d']),cal['doses'][cal['pick']])
    tok=t.tensor(w['ids'],device=C)
    mp=mapping(im,tok,c)
    y=t.empty((2,len(rr),s.W,s.H),device=C)
    def pieces():
        for i in range(n):yield i,slice(i*c,(i+1)*c)
    with s.layers(0)as (l,):
        for i,a in pieces():
            y[0,a]=s.block(l,x[a])
            y[1,a]=block0(l,x[a]+mp[a]@e[i],u[i:i+1],d[i:i+1])
    del x
    ix=t.tensor([v[1]for v in r],device=C)
    for k in range(1,40):
        if 8<=k<14 or 26<=k<32:
            active={ch:t.tensor([v[2]<=k<v[2]+6 and ch in v[3]for v in r],device=C)for ch in 'qkv'}
            with s.layers(k)as (l,):
                for i,a in pieces():
                    handles=[]
                    try:
                        for ch,mod in zip('qkv',triple(l)):
                            sel=active[ch][:,None]&(sf if ch=='q'else m)[a]
                            def hook(module,args,out,sel=sel):
                                val=out.reshape(2,c,s.W,-1)
                                return t.where(sel[None,:,:,None],val[:,ix],val).reshape_as(out)
                            handles.append(mod.register_forward_hook(hook))
                        y[:,a]=s.block(l,y[:,a].reshape(2*c,s.W,-1)).reshape(2,c,s.W,-1)
                    finally:
                        for hh in handles:hh.remove()
        else:s.fwd(y.view(-1,s.W,s.H),k,48)
        if k%4==3:s.log('intervention B'+str(k),int(96*(k+1)/40))
    scores=arr(s.score(y.view(-1,s.W,s.H),last.repeat(2))).reshape(2,n,c,11)
    assert np.isfinite(scores).all()
    np.save(s.out/'scores.npy',scores)
    pair=np.load(D54/read(D54/'inputs.json')[s.tag]/'result.npz')
    old=np.load(h/'effects.npz')['y'][cal['pick'],np.arange(n),:2]
    baseline=np.load(O53/(tag+'1/y.npy'))[:-2].reshape(-1,3,2,11)[w['ii'],0]
    targets=np.stack([np.concatenate([baseline,pair['base'][:-2].reshape(-1,3,2,11)[w['ii'],0]],1),
                      np.concatenate([old,pair['edited'][:,0,0]],1)])[:,:,[0,2,3,1]]
    err={'base':float(abs(scores[:,:,:4]-targets).max())}
    for k in (8,26):
        q,kv,j=[r.index((0,1,k,a))for a in ('q','kv','qkv')]
        err[str(k)]=max(float(abs(scores[:,:,kv]-scores[:,:,0]).max()),float(abs(scores[:,:,q]-scores[:,:,j]).max()))
    write(s.out/'errors.json',err);s.log(str(err),99)
    assert max(err.values())<.002
if __name__=='__main__':launch(run)
