"""Per-position backward geometry and transfer relative to each matched stop-gradient control."""
from p4654_audit import *
def stage(tg,key):
    p=B/(tg[0]+str(key))
    for f,h in read(p/'done.json').items():assert sha(p/f)==h
    return p
def recovery(truth,x,group):
    n=len(group)
    def energy(a):return (a.astype(float)**2).reshape(n,-1).mean(-1)
    def blocks(v):return np.array([v[group==k].mean()for k in np.unique(group)])
    e,d=blocks(energy(truth-x)),blocks(energy(truth))
    sample=np.random.default_rng(4654).integers(0,len(e),(5000,len(e)))
    assert d.min()>0
    r=1-e[sample].mean(1)/d[sample].mean(1)
    return np.round([1-e.mean()/d.mean(),*np.percentile(r,[2.5,97.5])],6).tolist()
def dot(a,b):
    return np.sum((a@b[0].swapaxes(-2,-1))*(b[1]@b[2].swapaxes(-2,-1)),axis=(-1,-2),dtype=float)
def wcos(x,d,y,e):
    return dot(x,(y,d,e))/np.sqrt(dot(x,(x,d,d))*dot(y,(y,e,e)))
def run(tg):
    check_write(B,50<<20)
    p=stage(tg,2);r=read(p/'spec.json')
    def v(k):return np.load(p/(k+'.npy'),mmap_mode='r')
    mask=v('mask');U=v('U');D=v('D');E=v('E')
    q=read(O53/'qualification.json');ds=q['dirs'];g=np.array([d['block'] for d in ds])
    ci=lambda x:bootstrap(np.asarray(x),g)
    n=len(U)
    def pool(X,m):return (np.asarray(X)*m[...,None]).sum(-2)/m.sum(-1,keepdims=True)
    def cosine(a,b):return (normalized(a)*normalized(b)).sum(-1)
    def mean2(x):return x.reshape(n,-1).mean(-1)
    sizes=read(p/'audit.json')['sizes']
    nat={};ctrl={};raw=[]
    name=mask[:,:, :,1]
    # Normalize after pooling; preserve all D and U arrays for re-analysis.
    d=pool(D,name);u=pool(U,name)
    obs={'Dname':d,'Vname':d[:,:,-sizes[-1]:],'Ename':pool(E,name),'Dsuffix':pool(D,mask[:,:,:,2]),'Uname':u}
    for k in [8,14,20,26,32]:
        obs['grad'+str(k)]=v('grad'+str(k))[:,:,0].astype('d')
    for k in [8,14,20,32]:
        obs['name'+str(k)]=v('h'+str(k))[:,:,0].astype('d')
        obs['last'+str(k)]=v('h'+str(k))[:,:,1].astype('d')
    for label,ix,iy in [('prefix',[0,1],[2,3]),('tail',[0,2],[1,3]),('both',[0],[3])]:
        a={}
        for key,x in obs.items():a[key]=ci(mean2(cosine(x[:,ix],x[:,iy])))
        # Full B0 matrix gradients. Crosses are computed after positional alignment, without materializing large matrices.
        vals=[]
        for i,j in zip(ix,iy):
            x,y,d0,d1=U[:,i],U[:,j],D[:,i],D[:,j]
            total=1-wcos(x,d0,y,d1)
            dx=1-wcos(x,d0,y,d0);dd=1-wcos(x,d0,x,d1)
            vals.append(np.stack([1-total,(total+dx-dd)*.5,(total+dd-dx)*.5]))
        a.update({l:ci(x)for l,x in zip(['Wcos','Winput','Wdown'],np.mean(vals,0))})
        nat[label]=a
    # Align to a natural donor for scores. For gradient displacement use recipient and donor with matched self-clamping.
    obs={k:normalized(x)for k,x in obs.items()}
    obs.update(blue=blue(v('scores').astype('d'))[:,:,None],f=v('blue').astype('d')[:,:,None])
    for layer in [8,26]:
        for mode in ['q','kv','qkv']:
            def pos(k,b):return r.index([k,3-k if b else k,layer,mode,b])
            a=[pos(k,False)for k in [0,3]];b=[pos(k,True)for k in [0,3]]
            target=a[::-1]
            info={}
            for key,x in obs.items():
                if key.startswith(('name','last'))or key=='Uname':continue
                truth=x[:,target]-x[:,a];change=x[:,b]-x[:,a]
                effect=mean2(np.linalg.norm(change,axis=-1))
                natural=x[:,[3,0]]-x[:,[0,3]]
                info[key]=dict(move=ci(effect),restore=recovery(truth,change,g),natural=recovery(natural,change,g),
                              clamp=ci(mean2(np.linalg.norm(x[:,a]-x[:,[0,3]],axis=-1))))
                if key in ('Dname','Vname','blue'):
                    for i,rec in enumerate(ds):
                        raw.append(dict(target=q['items'][rec['a']]['names'][0],block=g[i],layer=layer,mode=mode,metric=key,
                             move=effect[i],truthSq=float((truth[i]**2).sum()),errorSq=float(((truth-change)[i]**2).sum())))
            ctrl[str(layer)+mode]=info
    dump(tg+'_paths.csv',raw)
    write(B/(tg+'_paths.json'),dict(natural=nat,clamp=ctrl))
    for k,o in nat.items():print(tg,k,*[round(o[h][0],4)for h in ['name8','last8','Dname','Vname','Wcos','Winput','Wdown']])
    for k,o in ctrl.items():print(tg,k,o['Dname']['restore'],o['Dname']['natural'],o['blue']['restore'])
if __name__=='__main__':run(sys.argv[1])
