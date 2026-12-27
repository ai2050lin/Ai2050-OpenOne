"""Recompute only the changed suffix. Prefix equality follows from visibility, verified every layer."""
from p4686_panel import *
from p4685_route import s,t,runner,ar,Cache,array,psutil,last_score
from math import sqrt

class Prefix:
    def __init__(self,values,idx,slot):
        self.values=values
        self.idx=idx
        self.slot=slot
    def update(self,key,value,*args,**kw):
        merged=[]
        for cache,tail in zip(self.values,(key,value)):
            x=cache[self.idx]
            x.transpose(1,2)[ar(len(x))[:,None],self.slot]=tail.transpose(1,2)
            merged.append(x)
        return tuple(merged)

def norm(v):
    return v.norm(dim=-1,keepdim=True)

def unit(v):
    return v/norm(v).clamp_min(1e-18)

def measure(errors,key,v,tol=.005):
    err=float(v.abs().max())
    errors[key]=max(errors.get(key,0),err)
    assert err<tol,(key,err)

def variants(h,e,common,k,errors):
    n=h.size(0)
    i=ar(n)
    d=h[i^1]-h-e
    length=norm(d)
    assert length.min()>1e-9
    direction=unit(d)
    shared=d.reshape(-1,8,4,s.H).mean(0) if common is None else common
    shared=shared[i%8]
    start=h+e
    half=start+.5*d
    states=dict(noop=h,E=start,full=h[i^1],C=start+shared,individual=start+d-shared,half=half)
    meta=dict(size=array(length[...,0]))
    for a in range(5):
        if a<3:
            generator=t.Generator(device='cuda').manual_seed(4686000+100*k+a)
            u=t.randn(d.shape,device='cuda',generator=generator)
            label='random'+str(a)
        else:
            donor=(i+(8 if a==3 else -8))%n
            u=d[donor]
            label='other'+str(a-3)
            meta[label+'Cos']=array((unit(u)*direction).sum(-1))
            if a==3:states['raw']=start+length*unit(u)
        v=unit(u-(u*direction).sum(-1,keepdim=True)*direction)
        measure(errors,'orth',(v*direction).sum(-1),.001)
        x=half+sqrt(.75)*length*v
        states[label]=x
        real=(x-start)/length
        measure(errors,'scale',norm(real)-1,.001)
        measure(errors,'projection',(real*direction).sum(-1)-.5,.001)
        meta[label+'Dot']=array((real*direction).sum(-1))
        meta[label+'Norm']=array(norm(real)[...,0])
    np.savez(s.out/f'norms{k}.npz',**meta)
    return states

@t.no_grad()
def run():
    dev=s.out.name.endswith('t')
    rows=read(B/(s.tag+('_dev'if dev else '_test')+'.json'))
    train=None if dev else runner.verify(s.tag[0]+'t')
    if not dev:old.verify(B/'predict_lock.json')
    s.init_scores()
    x,p=runner.inputs([r['ids']for r in rows])
    idx=ar(len(p))
    slots=p[:,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    rot=tuple(a[0,slots]for a in s.rot)
    traces=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='float32',shape=(41,len(p),s.H))
    traces[0]=array(x[idx,p])
    suffix=x[idx[:,None],slots]
    e=suffix[idx^1]-suffix
    valid=(ar(s.W)[None,:]<slots[:,0,None])
    bag=(x*valid[...,None]).sum(1)/valid.sum(1)[:,None]
    np.save(s.out/'bag.npy',array(bag))
    np.save(s.out/'h0.npy',array(suffix))
    errors={}
    labels=[]
    live=None
    s.log('start',1)
    for k in range(40):
        if k in [8,14,20]:
            h=x[idx[:,None],slots]
            np.save(s.out/f'h{k}.npy',array(h))
            if k==20 and not dev:
                from p4686_predict import predict
                predict(s.tag,train,s.out)
                s.log('forecast-locked',26)
            if dev:
                c=(h[idx^1]-h-e).reshape(-1,8,4,s.H).mean(0)
                np.save(s.out/f'common{k}.npy',array(c))
            else:
                c=t.from_numpy(np.load(train/f'common{k}.npy')).cuda()
            states=variants(h,e,c,k,errors)
            labels.extend(f'{k}_{key}' for key in states)
            live=t.cat(([live]if live is not None else [])+list(states.values()))
            del states
        with s.layers(k)as (block,):
            mem=[]
            for batch in x.split(32):
                cache=Cache()
                batch.copy_(block(batch,position_embeddings=s.rot,past_key_values=cache if k>=8 else None,use_cache=False))
                if k>=8:mem.append(cache.full)
            measure(errors,'prefix',(x-x[idx^1])[valid])
            traces[k+1]=array(x[idx,p])
            if live is not None:
                kv=tuple(t.cat(v) for v in zip(*mem))
                for start in range(0,len(live),192):
                    y=live[start:start+192]
                    j=(ar(len(y))+start)%len(idx)
                    cache=Prefix(kv,j,slots[j])
                    y.copy_(block(y,position_embeddings=tuple(v[j]for v in rot),
                            attention_mask=mask[j],past_key_values=cache,use_cache=False))
                del kv,cache
            del mem
        progress=int(np.interp(k+1,[0,8,14,20,40],[1,5,13,25,98]))
        s.log('B'+str(k),progress)
    del traces
    z={'base':array(s.score(x,p))}
    for key,y in zip(labels,live.split(len(idx)),strict=True):
        z[key]=array(last_score(y[:,-1]))
        assert np.isfinite(z[key]).all()
        if key.endswith('noop'):measure(errors,key,z[key]-z['base'])
        if key.endswith('full'):measure(errors,key,z[key]-z['base'][np.arange(len(idx))^1])
    np.savez(s.out/'arms.npz',**z)
    write(s.out/'audit.json',dict(errors=errors,n=len(p),peakHost=psutil.Process().memory_info().peak_wset))

if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    runner.start(run)
