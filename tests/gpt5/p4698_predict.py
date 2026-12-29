from p4697_predict import *
from p4698_panel import R,base97
def dirs(tag):return [training(tag)[0],panel(tag),base97/tag[0]]
def fit(tag,out,doc):
    assert not (out/'arms.npz').exists()
    labels=[];mus=[]
    for dr in dirs(tag):
        arms=np.load(dr/'arms.npz')
        nat=center(arms['base'])
        pairs=np.array([b for a in range(4)for b in range(4)if a!=b])
        j=np.repeat(np.arange(len(nat)//4)*4,12)+np.tile(pairs,len(nat)//4)
        z=center(arms['dynamic'])
        m,r,d=components(z-nat[j])
        ma,ra,da=components(z)
        ez=lambda key:np.square(center(arms[key])-z).sum(1)
        advantage=(ez('end12')-ez('end6')).reshape(-1,3).mean(1) if 'end12' in arms else np.zeros(len(nat))
        power=np.square(z-nat[np.arange(len(z))//3]).sum(1).reshape(-1,3).mean(1)
        y=np.c_[nat,m,r,d,ma,ra,da,advantage,power]
        q=np.arange(len(nat))//4%2
        mu=np.stack([y[q==k].mean(0)for k in range(2)])
        labels.append(y-mu[q]);mus.extend(mu)
    y=np.vstack(labels)
    mus=np.array(mus)
    ans={}
    i,j=np.array(doc['edges']).T
    ids=i//4%24
    for level in (0,8,14):
        cent=[];data=[]
        for dr in dirs(tag)+[out]:
            b=np.load(dr/f'f{level}.npy',mmap_mode='r')
            q=np.arange(len(b))//4%(24 if dr==out else 2)
            xx=np.empty((len(b),np.prod(b.shape[1:])),np.float32)
            for f in np.unique(q):
                part=np.asarray(b[q==f],dtype=float)
                mg=part.mean(0)
                cent.append(mg[2:])
                xx[q==f]=unit(unit(part-mg).reshape(len(part),-1))
            data.append(xx)
        x=np.vstack(data[:-1])
        k=gram(x,x);w=gram(data[-1],x)
        if level==8:k8,w8=k,w
        if level==14:k,w=.7*k+.3*k8,.7*w+.3*w8
        u=unit(unit(cent-np.mean(cent[:6],0)).reshape(30,-1))
        coeff=u[6:]@u[:6].T@np.linalg.inv(u[:6]@u[:6].T+.4*np.eye(6))
        mu=mus.mean(0)+coeff@(mus-mus.mean(0))
        est=mu[ids]+w@np.linalg.solve(k+.4*np.eye(len(k)),y)
        nat,m,r,d,ma,ra,da=np.split(est[:,:77],7,axis=1)
        delta=means(m)[i]+(r-means(r))[i]+(d-means(d))[j]
        lab='e' if not level else ('h8' if level==8 else 'joint')
        ans[lab+'Base']=nat
        ans[lab+'Delta']=delta
        ans[lab]=nat[j]+delta
        ans[lab+'Common']=means(m)[i]
        if level==14:
            ans['add']=means(ma)[i]+(ra-means(ra))[i]+(da-means(da))[j]
            alt=i^2
            ans['alt']=nat[alt]+means(m)[i]+(r-means(r))[i]+(d-means(d))[alt]
            n=len(labels[-1])
            wh=u[4:6]
            off=mus[4:,77:]
            wm=off.mean(0)+u[6:]@wh.T@np.linalg.inv(wh@wh.T+.4*np.eye(2))@(off-off.mean(0))
            np.save(out/'window.npy',wm[ids]+w[:,-n:]@np.linalg.solve(k[-n:,-n:]+.4*np.eye(n),y[-n:,77:]))
        del data,x,xx
    ans['donor']=nat[j]
    ans['prior']=np.tile(mus.mean(0)[:11],(len(i),1))
    assert all(np.isfinite(v).all()for v in ans.values())
    np.savez(out/'blind.npz',**ans,**{key+'_55':margins(v)for key,v in ans.items()})
    write(out/'sealed.json',dict(time=time.strftime('%F %T'),hashes={p.name:sha(p)for p in out.iterdir()if p.suffix in ('.npz','.npy','.json')}))
