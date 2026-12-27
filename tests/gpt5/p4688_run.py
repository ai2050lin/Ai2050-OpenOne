"""Multi-site natural attention decomposition, with native suffix V scaling. No weight updates."""
from p4687_run import Prefix,runner,s,t,ar,Cache,array,psutil,last_score,check
from p4688_panel import *
class Values:
    def __init__(self,k,v):
        self.k=k
        self.v=v
    def update(self,*args,**kw):
        return self.k,self.v
bands=[14,20,26,32,40]
def band(k):return sum(k>=j for j in bands)-1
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
    post=(pos>=hi[:,None])&(pos<slots[:,:1])
    rot=tuple(a[0,slots]for a in s.rot)
    delta=t.from_numpy(np.load(prior87/s.tag[0]/'direction.npy')).cuda()[idx%2]
    lens=t.stack([z.mean(0)for z in s.head.split(list(map(len,s.cols)))])*s.net.model.norm.weight
    lens-=lens.mean(0,keepdim=True)
    np.save(s.out/'lens.npy',array(lens))
    errs={}
    labels=['self','zero','low','high','on','onlow','onhigh','post']+[f'w{a}{b}'for a in range(4)for b in 'lh']
    traces=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='float32',shape=(41,n,s.H))
    traces[0]=array(x[idx,p])
    live=None
    scores=[]
    norms=[]
    s.log('start',1)
    for k in range(40):
        h=x[idx[:,None],slots]
        if k in [0,4,8,14]:
            pooled=(x*name[...,None]).sum(1)/name.sum(1)[:,None]
            np.save(s.out/f'f{k}.npy',array(t.cat([pooled[:,None],x[idx,hi-1][:,None],h],1)))
            if k==14:
                if not training:
                    from p4688_predict import predict
                    predict(train,s.out)
                    s.log('forecast-locked',17)
                live=t.cat([h+delta if key.startswith('on')else h for key in labels])
        with s.layers(k)as (block,):
            assert block.self_attn.o_proj.bias is None
            mem=[]
            ref=[]
            for start in range(0,n,32):
                batch=x[start:start+32]
                j=idx[start:start+len(batch)]
                cache=Cache()
                def tap(m,args,out):
                    ref.append(out[0][ar(len(j))[:,None],slots[j]])
                hook=block.self_attn.register_forward_hook(tap)
                try:
                    batch.copy_(block(batch,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                finally:hook.remove()
                mem.append(cache.full)
            kv=tuple(t.cat(v)for v in zip(*mem))
            del mem
            reference=t.cat(ref)
            del ref
            # At a fixed natural state, V is additive over source positions after softmax.
            value=(kv[1]*name[:,None,:,None]).sum(2).flatten(1)/name.sum(1)[:,None]
            if k==0:raw=np.lib.format.open_memmap(s.out/'values.npy',mode='w+',dtype='float32',shape=(40,n,value.size(1)))
            raw[k]=array(value)
            parts=[]
            for start in range(0,n,128):
                j=idx[start:start+128]
                def direct(sel):
                    cache=Values(kv[0][j],kv[1][j]*sel[j,None,:,None])
                    return block.self_attn(block.input_layernorm(h[j]),position_embeddings=tuple(u[j]for u in rot),
                                  attention_mask=mask[j],past_key_values=cache)[0]
                own=direct(name)
                other=direct(~name)
                check(errs,'source', (own+other-reference[j])/(1+reference[j].abs()))
                parts.append(own)
            own=t.cat(parts)
            scores.append(array(own@lens.T))
            norms.append(array(t.stack([own.norm(dim=-1),reference.norm(dim=-1)],-1)))
            del parts,reference,own
            traces[k+1]=array(x[idx,p])
            if live is not None:
                for key,branch in zip(labels,live.split(n),strict=True):
                    d={'zero':-1,'low':-.1,'high':.1,'onlow':-.1,'onhigh':.1,'post':-1,
                       f'w{band(k)}l':-.1,f'w{band(k)}h':.1}.get(key,0)
                    sel=post if key=='post' else name
                    for start in range(0,n,192):
                        y=branch[start:start+192]
                        j=idx[start:start+len(y)]
                        val=kv[1][j]*(1+d*sel[j,None,:,None])
                        cache=Prefix((kv[0][j],val),ar(len(j)),slots[j])
                        y.copy_(block(y,position_embeddings=tuple(v[j]for v in rot),attention_mask=mask[j],
                               past_key_values=cache,use_cache=False))
                check(errs,'suffix',(live[:n]-x[idx[:,None],slots])/(1+x[idx[:,None],slots].abs()))
            del kv
        s.log('B'+str(k),int(np.interp(k+1,[0,14,40],[1,16,98])))
    del traces,raw
    z={key:array(last_score(y[:,-1]))for key,y in zip(labels,live.split(n),strict=True)}
    z['base']=array(s.score(x,p))
    check(errs,'replay',z['self']-z['base'])
    prior=np.load(prior87/(s.tag[0]+('t'if training else''))/'arms.npz')
    use=[i for i,r in enumerate(rows)if r['prior']is not None]
    check(errs,'previous',z['base'][use]-prior['natural'][[rows[i]['prior']for i in use]])
    use=[j for j in use if rows[j]['version']==0]
    check(errs,'operation',z['on'][use]-prior['0001'])
    assert all(np.isfinite(v).all()for v in z.values())
    np.savez(s.out/'arms.npz',**z)
    np.save(s.out/'direct.npy',np.stack(scores))
    np.save(s.out/'norms.npy',np.stack(norms))
    write(s.out/'audit.json',dict(errors=errs,n=n,peakHost=psutil.Process().memory_info().peak_wset))
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    if not sys.argv[2].endswith('t'):old.verify(B/'predict_lock.json')
    runner.start(run)
