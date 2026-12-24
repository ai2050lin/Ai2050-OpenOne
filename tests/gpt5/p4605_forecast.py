from p4605_base import *
def maps(dt):
    doc=get64()[0];x0=np.load(dt/'x0.npy',mmap_mode='r');x8=np.load(dt/'x8.npy',mmap_mode='r')
    ix=np.load(dt/'ix.npz')['route']
    rows=[doc['rows'][i] for i in ix]
    fam=np.array([doc['pairs'][i//16]['family'] for i in ix])
    role=np.arange(len(ix))%2
    assert np.all(ix.reshape(-1,4)[:82]%16==[0,3,6,9])and np.all(ix.reshape(-1,4)[82:]%16==[12,13,14,15])
    mask=np.array([[r['start']<=j<r['end']for j in range(33)]for r in rows])
    oi,ti=np.where(mask)
    end=np.array([r['end']-1 for r in rows]);last=np.array([len(r['ids'])-1 for r in rows])
    def gram(x):
        def norm(y):return y/np.maximum(np.linalg.norm(y,axis=-1,keepdims=True),1e-10)
        a=np.arange(len(rows))
        z=np.concatenate([norm((mask[:,None].astype('f')@x)[:,0]),norm(x[a,end]),norm(x[a,last])],1)
        z=z@z.T
        p=norm(x[oi,ti])
        return z,z[np.ix_(oi,oi)]+p@p.T
    base=gram(x8[0]);a=gram(x0);b1=gram(x8[1]-x8[0]);out={}
    for mode,order in enumerate((np.arange(len(ix)),oi)):
        ff=fam[order];rr=role[order];n=int((order<328).sum())
        for name,g in [('role',np.zeros_like(a[mode])),('emb',a[mode]),('hs8',base[mode]+b1[mode])]:
            h=np.zeros((len(ff)-n,n),'f')
            for r in [0,1]:
                for f in set(ff[n:]):
                    tr=np.flatnonzero((ff[:n]!=f)&(rr[:n]==r))
                    te=np.flatnonzero((ff[n:]==f)&(rr[n:]==r))
                    H=g[np.ix_(tr,tr)].astype(float)
                    C=g[np.ix_(te+n,tr)].astype(float)
                    C-=H.mean(0);C-=C.mean(1,keepdims=True)
                    H-=H.mean(0);H-=H.mean(1,keepdims=True)
                    h[np.ix_(te,tr)]=np.linalg.solve(H+np.eye(len(tr)),C.T).T+1/len(tr)
            need(np.max(abs(h.sum(1)-1))<1e-4 and not h[ff[n:,None]==ff[None,:n]].any(),'held families')
            out[name+str(mode)]=h
        out['q'+str(mode)]=order[n:]-328
    return out
def seal(a,b0):
    need(not (U/'seal.json').exists(),'seal exists')
    d=ok5(a);tr=ok5(b0)
    h=maps(d);np.savez(U/'maps.npz',**h)
    files=['maps.npz',a+'/local/index.json',b0+'/local/index.json']
    for l in range(26,32):
        y=np.load(tr/f'{l}.npz')
        preds={k+m:h[m+str(int(k in 'KV'))]@y[k] for k in 'QKVMY'for m in ['role','emb','hs8']}
        files.append(f'pred{l}.npz')
        np.savez(U/files[-1],**preds);print('sealed layer',l,flush=True)
    save(U/'seal.json',dict(code=sha(Path(__file__)),files={k:sha(U/k)for k in files},time=time.strftime('%Y-%m-%d %H:%M:%S')))
def score5(tag):
    d=ok5(tag);pr=jsonread(d.parent/'offline_plan.json')
    seal=jsonread(U/'seal.json')
    check(U/'seal.json',pr['design']['seal']);check(Path(__file__),seal['code'])
    for k,v in seal['files'].items():check(U/k,v)
    need(seal['time'].replace(' ','T')<jsonread(d/'index.json')['start'][:19],'time')
    sel,pairs,z,*_=ids5();mp=np.load(U/'maps.npz')
    err={}
    for l in range(26,32):
        y=np.load(d/f'{l}.npz');hat=np.load(U/f'pred{l}.npz')
        for k in 'QKVMY':
            own=mp['q'+str(int(k in 'KV'))]
            for method in ['zero','role','emb','hs8']:
                dif=y[k].astype(float)-(0 if method=='zero'else hat[k+method])
                v=(dif*dif).mean(-1)
                err.setdefault(k+method,[]).append((np.bincount(own,v)/np.bincount(own)).reshape(32,4))
    e={k:np.stack(v,-1)for k,v in err.items()};np.savez(U/'loss.npz',**e)
    res={}
    for g in (85,98):
        f=Families(pairs,g)
        tests=holm({k+m:f.test(e[k+m]-e[k+'hs8'])for k in 'QKVMY' for m in ('zero','role','emb')})
        res[g]=dict(tests=tests)
        for k in 'QKVMY':
            gains=[1-f.avg(e[k+'hs8'])/f.avg(e[k+m])for m in ('zero','role','emb')]
            print(g,k,np.round(gains,5),[round(tests[k+m]['adjusted'],5)for m in ('zero','role','emb')])
            res[g][k]=dict(gains=gains,layer=(1-e[k+'hs8'][f.on].mean((0,1))/e[k+'zero'][f.on].mean((0,1))).tolist())
    save(U/'forecast.json',res)
if __name__=='__main__':
    if sys.argv[1]=='score':score5(sys.argv[2])
    else:seal(*sys.argv[1:])
