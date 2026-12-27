"""Crossed readout of measured components. Prefix K/V remain natural."""
from p4689_run import Prefix,runner,s,t,ar,Cache,array,psutil,last_score,check
from p4691_panel import *
def project(ref,query,labels):
    centers=t.stack([ref[labels==j].mean(0)for j in range(8)])
    q=t.linalg.qr((centers[1:]-centers[0]).T,mode='reduced').Q
    return (query@q)@q.T

def intervene(h,train,k):
    n=len(h)
    ref=t.from_numpy(np.load(train/f'f{k}.npy')[:,2:]).cuda().reshape(3,24,2,-1)
    state=h.reshape(96,2,-1)
    matched=(ar(96)+24)%96
    distant=(ar(96)//24)*24+(ar(96)%24+3)%24
    result={}
    summary=[]
    rng=np.random.default_rng(4691)
    for r in range(3):
        mu=ref[r].mean(0)
        x=state-mu
        labels=ar(24)//3
        def split(groups):
            return t.stack([project(ref[r,:,f],x[:,f],groups)for f in [0,1]],1)
        common=split(labels)
        residual=x-common
        def scale(v,target):
            return v*(target.norm(dim=-1,keepdim=True)/v.norm(dim=-1,keepdim=True).clamp_min(1e-12))
        # Shuffle within wordpiece count strata to preserve prototype lengths.
        shuffled=labels.clone()
        for indices in [np.arange(0,24,3),np.flatnonzero(np.arange(24)%3)]:
            shuffled[indices]=labels[rng.permutation(indices)]
        random=scale(split(shuffled),common)
        own_c=scale(common.flip(1),common)
        wrong_c=scale(common[distant].flip(1),common)
        own_d=scale(residual.flip(1),residual)
        wrong_d=scale(residual[matched].flip(1),residual)
        other_d=scale(residual[distant].flip(1),residual)
        def norm(v):return v.norm(dim=-1)
        for a,b in [(random,common),(own_c,common),(wrong_c,common),(own_d,residual),(wrong_d,residual),(other_d,residual)]:
            assert (norm(a)/norm(b)-1).abs().max()<1e-4
        summary.append(array(t.stack([norm(common),norm(residual),norm(x),
                            (common*own_c).sum(-1)/norm(common).square(),
                            (residual*own_d).sum(-1)/norm(residual).square()],-1)))
        conditions=dict(noC=state-common,noD=state-residual,neither=mu.expand_as(state).clone(),
            random=state-random,half=state-.5*common,ownC=state-common+own_c,
            otherC=state-common+wrong_c,ownD=state-residual+own_d,
            wrongD=state-residual+wrong_d,otherD=state-residual+other_d)
        for label,value in conditions.items():
            result[f'{k}_{r}_{label}']=value.reshape_as(h)
    np.save(s.out/f'summary{k}.npy',np.stack(summary))
    result[f'{k}_self']=h.clone()
    return result

@t.no_grad()
def run():
    dev=s.out.name.endswith('t')
    train=None if dev else runner.verify(s.tag[0]+'t')
    rows=read(B/(s.tag+('_dev'if dev else '_test')+'.json'))
    n=len(rows)
    nf=n
    assert n==(144 if dev else 192)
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
                from p4691_predict import predict
                predict(s.tag,train,s.out)
                s.log('forecast-locked',30)
            if not dev and k in [8,14]:
                live.update(intervene(h,train,k))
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
                    if key.endswith('self'):
                        real=x[idx[:nf,None],slots[:nf]]
                        check(errs,'suffix',(branch-real)/(1+real.abs()))
                del kv
        s.log('B'+str(k),int(np.interp(k+1,[0,14,40],[1,29,98])))
    del traces
    z={key:array(last_score(v[:,-1]))for key,v in live.items()}
    z['base']=array(s.score(x,p))
    for k in ([] if dev else [8,14]):check(errs,'replay',z[str(k)+'_self']-z['base'][:nf])
    assert all(np.isfinite(v).all()for v in z.values())
    np.savez(s.out/'arms.npz',**z)
    write(s.out/'audit.json',dict(errors=errs,n=n,peakHost=psutil.Process().memory_info().peak_wset))
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    if not sys.argv[2].endswith('t'):old.verify(B/'predict_lock.json')
    runner.start(run)
