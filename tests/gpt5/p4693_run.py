"""Cross every directed pair. Instrument the direct name write at the receiver's native operating point."""
from p4692_run import Prefix,runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,mapping,differences
from p4693_panel import *
from p4693_predict import forecast
batch=160

class FullCache:
    def __init__(self,key,value):
        self.key=key
        self.value=value
    def update(self,*args,**kwargs):
        return self.key,self.value

def norm(x):
    return x.flatten(1).norm(dim=1)

def resize(x,length):
    return x*(length/norm(x).clamp_min(1e-20))[:,None,None]

def median(x):
    return x.reshape(-1,12).median(1).values.repeat_interleave(12)

def instrument(block,kv,h,mask,rot,rows,rec,don):
    # All paired prompts have identical positions and length within each quartet.
    key,val=kv
    assert block.self_attn.o_proj.bias is None
    def projected(index,values):
        args=dict(attention_mask=mask[index],position_embeddings=tuple(v[index] for v in rot),
                  past_key_values=FullCache(key[index],values))
        return block.self_attn(block.input_layernorm(h[index]),**args)[0]
    outputs=[]
    for start in range(0,len(rec),batch):
        i,j=rec[start:start+batch],don[start:start+batch]
        plan=mapping(rows,i,j)
        edge,_,pos,after,*_=plan
        delta=differences(val.transpose(1,2),plan)
        value=t.zeros_like(val[i])
        value.transpose(1,2)[edge,pos]=delta
        magnitude=norm(value)
        ordinary=projected(i,value)
        reverse=projected(j,value)
        value.zero_()
        value.transpose(1,2)[edge,after]=delta
        nearby=projected(i,value)
        outputs.append((ordinary,reverse,nearby,magnitude))
    return tuple(t.cat(a)for a in zip(*outputs))

def advance(block,kv,positions,mask,rot,rows,branch,rec,don=None,write_delta=None):
    for start in range(0,len(branch),batch):
        part=branch[start:start+batch]
        i=rec[start:start+batch]
        # Copy whole prefix from the original recipient. Only name values are replaced.
        key,val=kv
        if don is not None:
            j=don[start:start+batch]
            edge,_,pos,_,src,low,*_=mapping(rows,i,j)
            values=val[i]
            values.transpose(1,2)[edge,pos]=val.transpose(1,2)[src,low]
            cache=Prefix((key[i],values),ar(len(i)),positions[i])
        else:
            cache=Prefix(kv,i,positions[i])
        hook=None
        if write_delta is not None:
            add=write_delta[start:start+len(i)]
            def inject(module,inputs,output):
                return (output[0]+add,)+output[1:]
            hook=block.self_attn.register_forward_hook(inject)
        try:
            part.copy_(block(part,position_embeddings=tuple(v[i]for v in rot),attention_mask=mask[i],
                             past_key_values=cache,use_cache=False))
        finally:
            if hook is not None:hook.remove()

@t.no_grad()
def run():
    doc=read(B/f'{s.tag}.json')
    rows=doc['rows']
    rec,don=gpu(doc['edges']).T
    focus=t.where((rec%8)<4)[0]
    r,d=rec[focus],don[focus]
    s.init_scores()
    x,p=runner.inputs([row['ids'] for row in rows])
    idx=ar(len(rows))
    slots=p[:,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    lo,hi=[gpu([row[key]for row in rows])for key in ['lo','hi']]
    assert (hi+hi-lo<=slots[:,0]).all() and (hi[rec]==hi[don]).all() and (p[rec]==p[don]).all()
    span=(ar(s.W)[None,:]>=lo[:,None])&(ar(s.W)[None,:]<hi[:,None])
    rot=tuple(v[0,slots]for v in s.rot)
    errors={}
    traces=[]
    s.log('start',1)
    for k in range(40):
        h=x[idx[:,None],slots]
        if k in [0,4,8,14]:
            pooled=t.bmm(span[:,None].float(),x)/span.sum(1)[:,None,None]
            np.save(s.out/f'f{k}.npy',array(t.cat([pooled,x[idx,hi-1][:,None],h],1)))
        if k==14:
            forecast(s.tag,s.out,doc)
            s.log('locked',27)
            live={mode:h[r].clone()for mode in ['fixed','input','equal','other','near']}
            dynamic=h[rec]
            replay=h.clone()
        with s.layers(k)as (block,):
            mem=[]
            for start in range(0,len(x),32):
                part=x[start:start+32]
                cache=Cache()
                part.copy_(block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                if k>=14:mem.append(cache.full)
            if k>=14:
                kv=tuple(t.cat(v)for v in zip(*mem))
                advance(block,kv,slots,mask,rot,rows,replay,idx)
                ref=x[idx[:,None],slots]
                check(errors,'replay',array((replay-ref)/(1+ref.abs())))
                advance(block,kv,slots,mask,rot,rows,dynamic,rec,don)
                w,other,near,size=instrument(block,kv,h,mask,rot,rows,r,d)
                gain=norm(w)/size
                target=median(norm(w))
                changes=dict(fixed=w,input=resize(w,median(size)*gain),
                             equal=resize(w,target),other=resize(other,target),near=resize(near,target))
                traces.append(array(t.stack([size,norm(w),gain,norm(other),norm(near),target,
                    t.nn.functional.cosine_similarity(w.flatten(1),other.flatten(1)),
                    t.nn.functional.cosine_similarity(w.flatten(1),near.flatten(1))],1)))
                for mode,branch in live.items():
                    if mode in ('equal','other','near'):
                        check(errors,'match',array((norm(changes[mode])-target)/target.clamp_min(1e-14)))
                    advance(block,kv,slots,mask,rot,rows,branch,r,write_delta=changes[mode])
                if k==14:
                    check(errors,'first',array((dynamic[focus]-live['fixed'])/(1+dynamic[focus].abs())))
                del changes,w,other,near,kv
        s.log('B'+str(k),int(np.interp(k+1,[0,14,40],[1,26,98])))
    scores={key:array(last_score(v[:,-1]))for key,v in live.items()}
    scores.update(dynamic=array(last_score(dynamic[:,-1])),base=array(s.score(x,p)))
    check(errors,'end',array(last_score(replay[:,-1]))-scores['base'])
    assert all(np.isfinite(v).all()for v in scores.values()) and np.isfinite(traces).all()
    np.savez(s.out/'arms.npz',**scores,focus=array(focus).astype(int))
    np.save(s.out/'writes.npy',np.stack(traces))
    write(s.out/'audit.json',dict(n=len(rows),edges=len(rec),controls=len(r),errors=errors,host=psutil.Process().memory_info().peak_wset))
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    runner.start(run)
