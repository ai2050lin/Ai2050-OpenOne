"""Paired candidate log mass and local interventions under the same native BF16 Qwen stream."""
from p4549_base import *
def begin(t,x,p):
    i=t.arange(8,device='cuda')
    loc=p[:,5:8]
    cols=t.arange(64,device='cuda')[None,None,None]
    a,b,c,e=(p[:,j,None,None,None] for j in range(4))
    return i,loc,(cols>=a)&(cols<b),(cols>=c)&(cols<e),cols<=loc[:,None,:,None]
def diagnostics(t,net,layer,x,mask,rot,index):
    ii,loc,a,b,allowed=index
    q,k,v=net.qkv(layer,x,rot)
    out=t.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,scale=layer.self_attn.scaling)
    u=q.transpose(1,2)[ii[:,None],loc].transpose(1,2).float()
    raw=(u@k.float().transpose(2,3))*layer.self_attn.scaling
    logs=[raw.masked_fill(~m,-t.inf).logsumexp(-1) for m in (a,b,allowed)]
    metrics=t.stack([logs[0]-logs[1],(t.logaddexp(logs[0],logs[1])-logs[2]).exp()],-1)
    return out,metrics,raw,v
def finish(t,layer,x,out):
    a=x+layer.self_attn.o_proj(out.transpose(1,2).reshape(8,64,5120))
    return a+layer.mlp(layer.post_attention_layernorm(a))
def collect(p,d,data,patch=None):
    t,old,log=engine.gpu_entry(d,seconds=2400)
    rows=data['rows'];trace=[];extras={}
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        hs,pos,mask,rot=prep(t,old,net,rows)
        ind=[begin(t,h,x)for h,x in zip(hs,pos.split(8))]
        if patch is not None:patch.init(t,net,hs,mask,rot,pos)
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                rec=[]
                for j,x in enumerate(hs):
                    out,g,qk,v=diagnostics(t,net,layer,x,mask,rot,ind[j])
                    rec.append(g.half())
                    if patch is not None:patch.update(t,net,layer,l,j,x,mask,rot,ind[j],out,qk,v)
                    hs[j]=finish(t,layer,x,out)
                    if j==0 or j==len(hs)-1:
                        require(t.equal(hs[j],old.apply(layer,x,mask,rot)),'layer replay '+str(l))
                    if j==0:
                        require(t.equal(x[0,:int(pos[0,4])],x[1,:int(pos[0,4])]),'causality')
                trace.append(t.cat(rec).cpu().numpy())
                log('B'+str(l),l+1,41)
        ii=t.arange(8,device='cuda')
        y=t.cat([h[ii,k[:,-1]]for h,k in zip(hs,pos.split(8))])
        if patch is not None:extras=patch.done(t,net,y,log)
        scores=native_scores(t,net,y[:,None],log)[:,0]
        rr=np.concatenate([read8(t,net,z).cpu().numpy()for z in y.split(128)])
        raw=np.stack(trace,1)
        require(np.isfinite(raw).all()and np.isfinite(scores).all()and np.isfinite(rr).all(),'finite')
        log('done',41,41)
        check_write(d,raw.nbytes+sum(a.nbytes for a in extras.values())+32*2**20)
        np.savez(d/'field.npz',heads=raw,score=scores,read=rr,**extras)
if __name__=='__main__':
    p=protocol('discover',dict(SPEC49,cuda=True,part='dev',numeric='All 40x40 heads, three sites per row. QK logits recomputed float32 after native Q/K norms and RoPE, log ratio and total mass saved fp16. Native SDPA and MLP; reference checks on first and last batches of each layer.'),['native'],['roster'])
    gpu(p,collect,cases()['dev'])
