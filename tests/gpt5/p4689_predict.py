"""Cross-fitted early feature prediction. Never read test outputs or attributes."""
from p4689_panel import *
levels=[0,8,14]
arms=['base','low','high','zero','on']
def center(x):
    y=x.astype(float)
    return y-y.mean(-1,keepdims=True)
def predict(tag,train,dest):
    assert not (dest/'arms.npz').exists()
    a=read(B/f'{tag}_dev.json')
    b=read(B/f'{tag}_test.json')
    c=read(prior88/f'{tag}_dev.json')
    ref=prior88/(tag[0]+'t')
    saved={};weights={};meta={}
    for field in ['food','plant']:
        plant=field=='plant'
        filt=lambda r: (r['category']=='plant')==plant
        i=np.array([j for j,r in enumerate(a)if filt(r)])
        u=np.array([j for j,r in enumerate(b)if filt(r)])
        oldidx=np.array([j for j in range(len(c)) if j%12<2])
        anchor=[] if plant else [c[j]for j in oldidx]
        if not plant:assert [r['obj']for r in anchor]==[a[j]['obj']for j in i]
        fields=anchor+[a[j]for j in i]+[b[j]for j in u]
        n=len(anchor)+len(i)
        frame,group,dev=[np.array(col)for col in zip(*[(r['frame'],2*r['version']+r['role'],j<n or r['dev'])for j,r in enumerate(fields)])]
        held=np.flatnonzero(~dev)
        saved[field+'_ids']=u[held-n]
        def means(x):
            return np.array([[x[(frame[:len(x)]==f)&(group[:len(x)]==g)&dev[:len(x)]].mean(0,dtype=np.float64)for g in range(1+group.max())]for f in sorted(set(frame[:len(x)]))])
        def join(key):
            if key=='truth':
                def get(d,j):
                    with np.load(d/'arms.npz')as z:return center(np.stack([z[k][j]for k in (arms[:1]if plant else arms)],1))
            else:
                def get(d,j):return np.load(d/f'f{key}.npy',mmap_mode='r')[j]
            v=[get(train,i)]
            if not plant:v.insert(0,get(ref,oldidx))
            if key!='truth':v.append(get(dest,u))
            return np.concatenate(v)
        y=join('truth')
        mu=means(y)
        group_h=group[held]
        oldmean=mu[0,group_h]
        saved[field+'_old']=oldmean
        target=(y-mu[frame[:n],group[:n]]).reshape(n,-1)
        meta[field]={}
        for k in levels:
            x=join(k)
            avg=means(x)
            # Mean over dev objects, retaining all four suffix positions and coordinates.
            shift=(avg[1,:,2:]-avg[0,:,2:]).reshape(len(avg[0]),-1).astype(float)
            delta=(avg[2,:,2:]-avg[0,:,2:]).reshape(shift.shape).astype(float)
            beta=np.clip((shift*delta).sum(1)/np.maximum(1e-14,(shift**2).sum(1)),0,1)
            mu2=mu[0]+beta[:,None,None]*(mu[1]-mu[0])
            offset=np.stack([*mu,mu2])[frame[held],group_h]
            meta[field][k]=beta.tolist()
            gram=[]
            for l in range(x.shape[1]):
                v=x[:,l].astype(float)-avg[frame,group,l].astype(float)
                # Numerically identical within-cell slot rows are constant.
                if all(np.array_equal(x[:n,l][sel],np.broadcast_to(x[:n,l][sel][0],x[:n,l][sel].shape))
                       for sel in [(frame[:n]==f)&(group[:n]==g)for f in [0,1] for g in set(group)]):continue
                v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
                gram.append(v@v[:n].T)
            del x
            L=np.mean(gram,axis=0)
            K=.75*L+.25*L*L
            w=np.linalg.solve(K[:n]+.4*np.eye(n),K[held].T).T
            pred=(w@target).reshape(offset.shape)
            saved[field+'_'+str(k)]=offset+pred
            if k==14:
                saved[field+'_mean']=offset
                saved[field+'_raw']=oldmean+pred
            weights[field+str(k)]=w
    assert all(np.isfinite(v).all()for v in saved.values())
    path=dest/'forecast.npz'
    assert not path.exists()
    np.savez(path,**saved)
    np.savez(dest/'weights.npz',**weights)
    write(dest/'lock.json',dict(time=time.strftime('%F %T'),digest=sha(path),code=sha(Path(__file__)),train=sha(train/'done.json'),
        features={k:sha(dest/f'f{k}.npy')for k in levels},weights=sha(dest/'weights.npz'),targets=arms,beta=meta))
