from p4605_base import *
def calc():
    sd=ok5('share1');tr=ok5('train1');te=ok5('test1')
    config=jsonread(ROOT/'models/hf/Qwen3-14B/config.json')
    need(config['rope_theta']==1000000 and not config['rope_scaling'],'rope')
    doc=get64()[0];sel=ids5()[0];rows=np.load(sd/'ix.npz')['route']
    fam=np.array([doc['pairs'][i//16]['family'] for i in rows])
    seq=[doc['rows'][j] for j in rows]
    mask=np.array([[r['start']<=j<r['end']for j in range(33)]for r in seq])
    aidx,token=np.where(mask)
    P=np.array([len(r['ids'])-1 for r in seq])
    F=np.array([r['end']-1 for r in seq])
    x=np.load(sd/'x8.npy',mmap_mode='r')
    def gram(x):
        n=lambda a:a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-10)
        g=np.concatenate([n((mask[:328,None].astype('f')@x)[:,0]),n(x[np.arange(328),F[:328]]),n(x[np.arange(328),P[:328]])],1)
        g=g@g.T;i=aidx<328;u=aidx[i];h=n(x[u,token[i]])
        return g,g[np.ix_(u,u)]+h@h.T
    g0=gram(x[0,:328]);gd=gram(x[1,:328]-x[0,:328])
    held=np.load(U/'maps.npz')
    weights=[];indices=[]
    for k,oi in enumerate([np.arange(len(seq)),aidx]):
        tr0=oi[oi<328];f=fam[tr0];r=tr0%2;G=g0[k]+gd[k]
        chosen=np.flatnonzero(np.isin(tr0//4,sel[:24]))
        h=np.zeros((len(chosen),len(tr0)),'f')
        for fa in np.unique(f):
            for form in (0,1):
                i=np.flatnonzero((f!=fa)&(r==form))
                j=np.flatnonzero((f[chosen]==fa)&(r[chosen]==form))
                M=G[np.ix_(i,i)].astype(float);C=G[np.ix_(chosen[j],i)].astype(float)
                C-=M.mean(0);C-=C.mean(1,keepdims=True)
                M-=M.mean(0);M-=M.mean(1,keepdims=True)
                h[np.ix_(j,i)]=np.linalg.solve(M+np.eye(len(i)),C.T).T+1/len(i)
        need(not h[f[chosen,None]==f[None,:]].any() and np.max(abs(h.sum(1)-1))<.0001,'leak')
        weights.append(np.concatenate([h,held['hs8'+str(k)]]))
        indices.append((chosen,len(tr0),np.r_[tr0[chosen],oi[oi>=328]]))
    def rope(x,pos):
        h=x.reshape(len(x),-1,128)
        a=pos[:,None,None]*(1e6**(-np.arange(64)/64))
        z=np.cos(a).astype('f');w=np.sin(a).astype('f')
        l,r=h[:,:,:64],h[:,:,64:]
        return np.concatenate([z*l-w*r,w*l+z*r],2).reshape(x.shape)
    def stats(z,hat,ix):
        ans=[]
        for v in [z*z,hat*hat,z*hat]:
            m=np.bincount(ix,v.mean(1),minlength=len(seq))/np.maximum(1,np.bincount(ix,minlength=len(seq)))
            ans.append([m[:328].reshape(-1,4)[sel[:24]].mean(),m[328:424].mean(),m[424:].mean()])
        return np.array(ans)
    entries=defaultdict(list)
    for l in range(26,32):
        f=np.load(tr/f'{l}.npz');t0=np.load(te/f'{l}.npz');pred=np.load(U/f'pred{l}.npz')
        for key in 'QKVMY':
            i=int(key in 'KV')
            chosen,m,ix=indices[i];v=f[key];gold=np.concatenate([v[chosen],t0[key]])
            out=weights[i]@v
            need(np.max(abs(out[len(chosen):]-pred[key+'hs8']))<1e-4,'replay')
            entries[key].append(stats(gold,out,ix))
            if key in 'QK':
                pos=P if not i else token
                z=rope(weights[i]@rope(v,-pos[:m]),np.r_[pos[chosen],pos[m:]])
                entries[key+'rot'].append(stats(gold,z,ix))
    report={}
    for k,v in entries.items():
        a,b,c=np.sum(v,axis=0)
        z=dict(gain=((2*c-b)/a).tolist(),cos=(c/(a*b)**.5).tolist(),relativeNorm=(b/a)**.5)
        print(k,np.round(z['gain'],4),np.round(z['cos'],4),np.round(z['relativeNorm'],3))
        z['relativeNorm']=z['relativeNorm'].tolist();report[k]=z
    save(U/'diagnostic.json',report)
if __name__=='__main__':calc()
