"""Four-way intervention. Prefix includes every position before the last four tokens."""
from p4686_run import Prefix,runner,s,t,ar,Cache,array,psutil,last_score
from p4686_retry import check
from p4687_panel import *
from itertools import product

@t.no_grad()
def run():
    training=s.out.name.endswith('t')
    train=None if training else runner.verify(s.tag[0]+'t')
    rows=read(B/(s.tag+('_dev'if training else '_test')+'.json'))
    n=len(rows)
    if not training:rows+=read(B/f'{s.tag}_screen.json')
    s.init_scores()
    x,p=runner.inputs([r['ids']for r in rows])
    idx=ar(n)
    rec=idx[idx%12<4]
    def get(k):
        return t.tensor([r[k]for r in rows[:n]if r['version']==0],device='cuda')
    wrong=get('wrong')
    matched=p[wrong]==p[rec]
    # Outside the length match skip all wrong arms, flagged and excluded.
    wrong=t.where(matched,wrong,rec)
    slots=p[:,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    rot=tuple(a[0,slots]for a in s.rot)
    h0=np.load(prior86/(s.tag[0]+'t')/'h0.npy')[:2]
    c=np.load(prior86/(s.tag[0]+'t')/'common14.npy')[:2]
    delta=t.from_numpy(c+h0[::-1]-h0).cuda()[rec%2]
    np.save(s.out/'direction.npy',array(delta[:2]))
    valid=ar(s.W)[None,:]<slots[:n,:1]
    errors={}
    labels=[];ks=[];vs=[];hs=[];ops=[]
    def add(key,a,b,h,op):
        labels.append(key);ks.append(a);vs.append(b);hs.append(h);ops.append(op)
        assert t.equal(p[a],p[b])
    for a,b,h,o in product(range(2),repeat=4):
        add(f'{a}{b}{h}{o}',wrong if a else rec,wrong if b else rec,wrong if h else rec,o)
    for key in ['alias','control','repeat','color']:
        other=get(key)
        for prefix in [0,1]:
            for o in [0,1]:
                d=other if prefix else rec
                add(key+str(prefix)+str(o),d,d,rec if prefix else other,o)
    K=t.cat(ks);V=t.cat(vs)
    traces=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='float32',shape=(41,len(p),s.H))
    traces[0]=array(x[ar(len(p)),p])
    live=None
    s.log('start',1)
    for k in range(40):
        if k in [0,8,14]:
            h=x[idx[:,None],slots[:n]]
            bag=(x[:n]*valid[...,None]).sum(1)/valid.sum(1)[:,None]
            np.save(s.out/f'f{k}.npy',array(t.cat([bag[:,None,:],h],1)))
            if k==14:
                if not training:
                    from p4687_predict import predict
                    predict(train,s.out,rec.cpu().numpy(),wrong.cpu().numpy())
                    s.log('forecast-locked',21)
                live=t.cat([h[i]+o*delta for i,o in zip(hs,ops)])
        with s.layers(k)as (block,):
            mem=[]
            for batch in x.split(32):
                cache=Cache()
                batch.copy_(block(batch,position_embeddings=s.rot,past_key_values=cache if k>=14 else None,use_cache=False))
                if k>=14:mem.append(cache.full)
            check(errors,'prefix',(x[:n]-x[idx^1])[valid])
            traces[k+1]=array(x[ar(len(p)),p])
            if live is not None:
                kv=tuple(t.cat(v) for v in zip(*mem))
                for start in range(0,len(live),192):
                    y=live[start:start+192]
                    a=K[start:start+len(y)];b=V[start:start+len(y)]
                    cache=Prefix((kv[0][a],kv[1][b]),ar(len(y)),slots[a])
                    y.copy_(block(y,position_embeddings=tuple(v[a] for v in rot),
                            attention_mask=mask[a],past_key_values=cache,use_cache=False))
                del kv,cache
            del mem
        s.log('B'+str(k),int(np.interp(k+1,[0,14,40],[1,20,98])))
    del traces
    base=array(s.score(x,p))
    z={'natural':base[:n],'donor':wrong.cpu().numpy(),'rec':rec.cpu().numpy()}
    if not training:np.save(s.out/'screen.npy',base[n:])
    for key,y in zip(labels,live.split(len(rec)),strict=True):
        z[key]=array(last_score(y[:,-1]))
        assert np.isfinite(z[key]).all()
    check(errors,'self',z['0000']-base[rec.cpu().numpy()])
    check(errors,'other',z['1110']-base[wrong.cpu().numpy()])
    np.savez(s.out/'arms.npz',**z)
    write(s.out/'audit.json',dict(errors=errors,n=n,screen=len(p)-n,peakHost=psutil.Process().memory_info().peak_wset))

if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    if not sys.argv[2].endswith('t'):old.verify(B/'predict_lock.json')
    runner.start(run)

