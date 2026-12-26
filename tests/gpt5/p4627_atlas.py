from p4627_cause import *
from collections import defaultdict
def ci(x,alpha=.05):
    v=np.asarray(x,dtype=np.float64)
    assert np.isfinite(v).all()and v.ndim==1 and len(v)>0
    r=np.random.default_rng(4627).integers(0,len(v),(5000,len(v)))
    return [float(v.mean()),*np.quantile(v[r].mean(1),[alpha/2,1-alpha/2]).tolist()]
def angle(x,y):
    return (x*y).sum(-1)/np.maximum(np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1),1e-9)
def atlas():
    check_write(U,4<<30)
    d=read(U/'design.json');rr=mainrows(d);pairs=d['pairs'];src=verify27('atlas1')
    y=np.load(src/'scores.npy')
    n=len(rr);fig={}
    assert len(y)==n+13
    levels=np.load(src/'levels.npy')
    blank=y[n:n+12].reshape(2,2,3,-1)
    for k,label0 in enumerate(['flower','leaf','order']):
        z=slice(0,11) if k<2 else slice(11,None)
        scored={}
        for panel0 in (['alias','two']if k==0 else ['two']if k==1 else ['order']):
            jj=[i for i,r in enumerate(rr)if r['k']==k and r['truth']!=None and pairs[r['pair']]['panel']==panel0]
            group=defaultdict(list)
            for i in jj:
                r=rr[i];group[r['pair']].append(i)
            ids=np.array(list(group.values()))
            gold=np.array([rr[i]['truth']for i in ids.flat]).reshape(len(ids),-1,2,2,2)
            hat=y[ids,z].argmax(-1).reshape(gold.shape)
            b=blank[:,:,k,z].argmax(-1)[None,None,:,:,None]
            ok=(gold==hat)
            acc=ok.mean((1,2,3,4));pred=(gold==b).mean((1,2,3,4))
            diff=(gold[:,0,0,0,0]!=gold[:,0,0,0,1])
            match=ok.mean((1,2,3,4))-(gold==hat[...,::-1]).mean((1,2,3,4))
            scored[panel0]=dict(groups=len(group),n=int(gold.size),hits=int(ok.sum()),accuracy=ci(acc),vs_unknown=ci(acc-pred),blank=pred.mean(),majority=np.bincount(gold.flatten()).max()/gold.size,counts=np.bincount(hat.flatten()).tolist(),pre=ci(ok[:,:,:,1].mean((1,2,3))),post=ci(ok[:,:,:,0].mean((1,2,3))),both=int(ok.all((1,2,3,4)).sum()),different=int(diff.sum()),vs_swap=ci(match[diff])if diff.any()else None)
        fig[label0]=scored
    # paired forward contrasts, grouped per family/genus
    a=np.load(src/'d14.npy',mmap_mode='r');b=np.load(src/'d8.npy',mmap_mode='r')
    curves={};metrics={}
    for panel0 in ['alias','order','two']:
        chosen=np.array([pairs[r['pair']]['panel']==panel0 for r in rr[::24]])
        g=2 if panel0=='alias'else 1
        def groupavg(u):return u.reshape(-1,g,*u.shape[1:]).mean(1)
        l=levels[:,chosen].astype('float64')
        curves[panel0]=l.mean((1,2)).tolist()
        v=(a[chosen]-b[chosen]).reshape(chosen.sum(),2,2,3,-1)
        norm=lambda x:np.linalg.norm(x,axis=-1)
        ia=v[:,:,:,0]-v[:,:,:,1]
        ib=v[:,:,:,1]-v[:,:,:,2]
        self0=norm(v[:,0,:,:2]-v[:,1,:,:2]).mean(-1)
        tr=norm(ia).mean(1)
        ctrl=groupavg((tr-self0)[:,1])
        out=dict(new_pre=ci(groupavg(tr[:,1])),rewrite=ci(groupavg(self0[:,1])),over=ci(ctrl,.05/3),postmax=float(tr[:,0].max()),leaf_order=ci(groupavg(norm(ib).mean(1)[:,1])),frame_cos=ci(groupavg(angle(ia[:,0,1],ia[:,1,1]))))
        if g==2:
            # mean pooling over valid name pieces, lengths differ across names
            lengths=np.array([len(r['ids'])-17 for r in rr[::24]])[chosen]
            pooled=(ia[:,:,1].reshape(-1,2,11,5120).sum(2)/lengths[:,None,None]).mean(1)
            out['alias_cos']=ci(angle(pooled[::2],pooled[1::2]))
            out['wrong_cos']=ci(angle(pooled[::2],np.roll(pooled[1::2],1,axis=0)))
        metrics[panel0]=out
    write(U/'atlas.json',dict(facts=fig,increments=metrics,levels=curves,layout='hs0..40,post/pre,object/flower-leaf/leaf-order/flower-rewrite,name/answer. L2 means, names padded with zero after delta.',max_nonvisible=max(read(src/'audit.json')['err'])))
    print(fig,metrics)
if __name__=='__main__':atlas()
