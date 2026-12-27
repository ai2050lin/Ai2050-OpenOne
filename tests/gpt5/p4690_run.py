"""Causal removal of early category projections at four suffix positions."""
from p4689_run import Prefix,runner,s,t,ar,Cache,array,psutil,last_score,check
from p4690_panel import *

def axes(x,labels):
    centers=t.stack([x[labels==i].mean(0)for i in range(8)])
    # orthonormal span of the seven contrasts
    return t.linalg.qr((centers[1:]-centers[0]).T,mode='reduced').Q

def intervene(features,train,k,n):
    refs=t.from_numpy(np.load(train/f'f{k}.npy')[:192,2:]).cuda().reshape(32,6,-1)
    actual=features[:n].reshape(96,6,-1)
    category=ar(32)//4
    rng=np.random.default_rng(4690)
    shuffled=[t.tensor(rng.permutation(32)//4,device='cuda')for _ in range(3)]
    removed=[]
    control=[]
    for i in range(6):
        z=refs[:,i]
        u=actual[:,i]-z.mean(0)
        def projection(groups):
            q=axes(z,groups)
            return (u@q)@q.T
        part=projection(category)
        removed.append(part)
        others=[]
        for g in shuffled:
            v=projection(g)
            others.append(v*(part.norm(dim=1)/v.norm(dim=1).clamp_min(1e-9))[:,None])
        control.append(t.stack(others))
    part=t.stack(removed,1).reshape_as(features[:n])
    controls=t.stack(control,2).reshape(3,*part.shape)
    amplitude=part.flatten(1).norm(dim=1)
    mismatch=(controls.flatten(2).norm(dim=2)/amplitude-1).abs().max().item()
    assert mismatch<1e-4
    np.save(s.out/f'amplitude{k}.npy',array(amplitude))
    labels=['remove','half','perm0','perm1','perm2','restore']
    orig=features[:n]
    return {str(k)+key:orig-v for key,v in zip(labels,[part,.5*part,*controls,part-part])}

@t.no_grad()
def run():
    dev=s.out.name.endswith('t')
    train=None if dev else runner.verify(s.tag[0]+'t')
    rows=read(B/(s.tag+('_dev'if dev else '_test')+'.json'))
    n=len(rows)
    nf=sum(not r['plant'] for r in rows)
    assert nf==(192 if dev else 576) and all(not r['plant']for r in rows[:nf])
    s.init_scores()
    x,p=runner.inputs([r['ids']for r in rows])
    idx=ar(n)
    slots=p[:,None]+ar(4)-3
    pos=ar(s.W)[None,:]
    mask=pos[:,None,None,:]<=slots[:,None,:,None]
    lo,hi=(t.tensor([r[key]for r in rows],device='cuda')for key in ['lo','hi'])
    name=(pos>=lo[:,None])&(pos<hi[:,None])
    rot=tuple(a[0,slots]for a in s.rot)
    errs={}
    traces=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='float32',shape=(41,n,s.H))
    traces[0]=array(x[idx,p])
    live={}
    s.log('start',1)
    for k in range(40):
        h=x[idx[:,None],slots]
        if k in [0,4,8,14]:
            pooled=t.bmm(name[:,None].float(),x).squeeze(1)/name.sum(1)[:,None]
            np.save(s.out/f'f{k}.npy',array(t.cat([pooled[:,None],x[idx,hi-1][:,None],h],1)))
            if not dev and k==14:
                from p4690_predict import predict
                predict(s.tag,train,s.out)
                s.log('forecast-locked',30)
            if not dev and k in [8,14]:
                live.update(intervene(h,train,k,nf))
        with s.layers(k)as (block,):
            mem=[]
            for start in range(0,n,32):
                batch=x[start:start+32]
                cache=Cache()
                batch.copy_(block(batch,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                if live and start<nf:mem.append(cache.full)
            traces[k+1]=array(x[idx,p])
            if live:
                kv=tuple(t.cat(v)for v in zip(*mem))
                del mem
                for key,branch in live.items():
                    for start in range(0,nf,192):
                        y=branch[start:start+192]
                        j=idx[start:start+len(y)]
                        cache=Prefix(kv,j,slots[j])
                        y.copy_(block(y,position_embeddings=tuple(v[j]for v in rot),attention_mask=mask[j],
                               past_key_values=cache,use_cache=False))
                    if key.endswith('restore'):
                        real=x[idx[:nf,None],slots[:nf]]
                        check(errs,'suffix',(branch-real)/(1+real.abs()))
                del kv
        s.log('B'+str(k),int(np.interp(k+1,[0,14,40],[1,29,98])))
    del traces
    z={key:array(last_score(v[:,-1]))for key,v in live.items()}
    z['base']=array(s.score(x,p))
    for k in ([] if dev else [8,14]):check(errs,'replay',z[str(k)+'restore']-z['base'][:nf])
    assert all(np.isfinite(v).all()for v in z.values())
    np.savez(s.out/'arms.npz',**z)
    write(s.out/'audit.json',dict(errors=errs,n=n,peakHost=psutil.Process().memory_info().peak_wset))
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    if not sys.argv[2].endswith('t'):old.verify(B/'predict_lock.json')
    runner.start(run)
