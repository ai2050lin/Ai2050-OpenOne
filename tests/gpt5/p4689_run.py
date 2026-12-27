"""Qwen and GLM natural multi-template panel, food V and shared suffix controls."""
from p4687_run import Prefix,runner,s,t,ar,Cache,array,psutil,last_score,check
from p4689_panel import *
@t.no_grad()
def run():
    training=s.out.name.endswith('t')
    train=None if training else runner.verify(s.tag[0]+'t')
    rows=read(B/(s.tag+('_dev'if training else '_test')+'.json'))
    n=len(rows)
    s.init_scores()
    x,p=runner.inputs([r['ids']for r in rows])
    idx=ar(n)
    slots=p[:,None]+ar(4)-3
    pos=ar(s.W)[None,:]
    mask=pos[:,None,None,:]<=slots[:,None,:,None]
    lo,hi=(t.tensor([r[k]for r in rows],device='cuda')for k in ['lo','hi'])
    name=(pos>=lo[:,None])&(pos<hi[:,None])
    nf=sum(r['category']!='plant' for r in rows)
    assert nf%32==0 and all(r['category']!='plant' for r in rows[:nf])
    rot=tuple(a[0,slots]for a in s.rot)
    delta=t.from_numpy(np.load(prior87/s.tag[0]/'direction.npy')).cuda()[idx[:nf]%2]
    errs={}
    labels=['self','zero','low','high','on']
    traces=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='float32',shape=(41,n,s.H))
    traces[0]=array(x[idx,p])
    live=None
    scores=[]
    norms=[]
    s.log('start',1)
    for k in range(40):
        h=x[idx[:,None],slots]
        if k in [0,8,14]:
            pooled=t.bmm(name[:,None].float(),x).squeeze(1)/name.sum(1)[:,None]
            np.save(s.out/f'f{k}.npy',array(t.cat([pooled[:,None],x[idx,hi-1][:,None],h],1)))
            if k==14:
                if not training:
                    from p4689_predict import predict
                    predict(s.tag,train,s.out)
                    s.log('forecast-locked',17)
                live=t.cat([h[:nf]+delta if key=="on" else h[:nf] for key in labels])
        with s.layers(k)as (block,):
            assert block.self_attn.o_proj.bias is None
            mem=[]
            for start in range(0,n,32):
                batch=x[start:start+32]
                cache=Cache()
                batch.copy_(block(batch,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                if start<nf and k>=14:mem.append(cache.full)
            kv=tuple(t.cat(v)for v in zip(*mem))
            del mem
            traces[k+1]=array(x[idx,p])
            if live is not None:
                for key,branch in zip(labels,live.split(nf),strict=True):
                    d={'zero':-1,'low':-.1,'high':.1}.get(key,0)
                    sel=name
                    for start in range(0,nf,192):
                        y=branch[start:start+192]
                        j=idx[start:start+len(y)]
                        val=kv[1][j]*(1+d*sel[j,None,:,None])
                        cache=Prefix((kv[0][j],val),ar(len(j)),slots[j])
                        y.copy_(block(y,position_embeddings=tuple(v[j]for v in rot),attention_mask=mask[j],
                               past_key_values=cache,use_cache=False))
                check(errs,'suffix',(live[:nf]-x[idx[:nf,None],slots[:nf]])/(1+x[idx[:nf,None],slots[:nf]].abs()))
            del kv
        s.log('B'+str(k),int(np.interp(k+1,[0,14,40],[1,16,98])))
    del traces
    z={key:array(last_score(y[:,-1]))for key,y in zip(labels,live.split(nf),strict=True)}
    z['base']=array(s.score(x,p))
    check(errs,'replay',z['self']-z['base'][:nf])
    assert all(np.isfinite(v).all()for v in z.values())
    np.savez(s.out/'arms.npz',**z)
    write(s.out/'audit.json',dict(errors=errs,n=n,peakHost=psutil.Process().memory_info().peak_wset))
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    if not sys.argv[2].endswith('t'):old.verify(B/'predict_lock.json')
    runner.start(run)
