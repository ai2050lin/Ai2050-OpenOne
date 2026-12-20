"""Single-block causal localization. The measured endpoint is the source state, not a new answer replay."""
from contextlib import ExitStack
from p4542_base import *
NAMES='F W a0 m0 a1 m1 a2 m2 a3 m3 a0rescue m0rescue q0 k0 v0 am0'.split()
SPEC=dict(names=NAMES,scope='Follow-up on exposed P4542 input result. Four native blocks only, held resident. Compare donor vs original name prefix at actually different tokens, identical following name tokens before end, first different token. End of name never measured here. No new final behavior or storage inference. 1500s.',
 treatment='Swap embeddings. At a single block clamp attention output (a) or MLP write (m) to recipient natural. Also clamp only Q, K, or V on B0, both B0 sublayers, or restore natural donor MLP0 on a0 and donor MLP1 on m0. Intervention on all positions, scored before name end. Later positions cannot affect earlier. Same alignment, causal mask. W and F reproduce native underlying states and P4542 input energies. Store aggregate moments per original row, stage, site and intervention. Include control comparing directions normalized to unit norm independently, with epsilon for numerical safety.',
 criterion='Primary B4 input at different source tokens, scores vs W for same 382 alias pairs primary. Compare potential concentration within B0..3. A single-block clamp counts as strong loss if upper R<.5 in both orders in raw and unit directions and paired excess loss over each other same-type clamp lower>0. Q/K/V and rescue exploratory. No unique address claim.')
def metrics(t,y,pools):
    values=[]
    for u in (y,t.nn.functional.normalize(y,dim=-1)):
        d=u-u[:1];v=d[1:2]
        stats=t.stack([sq(d-v),sq(d),dot(v,d)],-1)
        values.append(t.einsum('bst,abtc->bsac',pools,stats))
    return t.stack(values,1)
def run(p,d,layout):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout
    t,old,log=engine.gpu_entry(d,seconds=1500)
    with t.inference_mode(),ExitStack() as stack:
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        layers=[stack.enter_context(net.block(k))for k in range(4)]
        base4=np.load(D/'input/local/input.npz')['traces'][:5]
        hs,pos,mask,rot=prepare(t,net,dict(meta=dict(qid=ids)))
        first=diff&(np.cumsum(diff,axis=1)==1);vis=same&(np.cumsum(diff,axis=1)>0)
        pools=t.tensor(np.stack([diff,vis,first],1),device='cuda',dtype=t.float32)
        peer=t.arange(8,device='cuda')^1
        saved=[];log('prepared',1,len(hs)+1)
        for batch,v in enumerate(hs):
            sl=slice(batch*8,batch*8+8)
            h=[v,v[peer]]+[v[peer]]*14
            moments=[metrics(t,t.stack(h).float(),pools[sl])]
            for l,layer in enumerate(layers):
                a=layer.self_attn;out=[];clean=old.apply(layer,h[0],mask,rot)
                for n,key in enumerate(NAMES):
                    if 2<=n<10 and (n-2)//2>l:
                        out.append(out[1]);continue
                    x=h[n];q,k,val=net.qkv(layer,x,rot)
                    if n==0:Q,K,V=q,k,val
                    if l==0:
                        if key=='q0':q=Q
                        if key=='k0':k=K
                        if key=='v0':val=V
                    y=t.nn.functional.scaled_dot_product_attention(q,k,val,attn_mask=mask,scale=a.scaling)
                    o=a.o_proj(y.transpose(1,2).contiguous().view(8,64,5120))
                    if n==0:o0=o
                    if key=='a'+str(l)or (l==0 and key in ['a0rescue','am0']):o=o0
                    r=x+o;m=layer.mlp(layer.post_attention_layernorm(r))
                    if n==0:m0=m
                    if n==1:m1=m
                    if key=='m'+str(l)or (l==0 and key in ['m0rescue','am0']):m=m0
                    if (key=='a0rescue'and l==0)or (key=='m0rescue'and l==1):m=m1
                    out.append(r+m)
                require(t.equal(clean,out[0])and t.equal(clean[peer],out[1]),'native replay')
                h=out;moments.append(metrics(t,t.stack(h).float(),pools[sl]))
            saved.append(t.stack(moments,0).cpu().numpy())
            if (batch+1)%40==0:
                log('source',batch+2,len(hs)+1);check_write(d,512*2**20)
        result=np.concatenate(saved,axis=1)
        target=result[:,:,0,:2,0,0]
        require(np.allclose(target,base4[:,:,:,0,0],atol=1e-6,rtol=3e-5),'prefix energy')
        np.savez(d/'blocks.npz',raw=raw,ix=ix,metrics=result)
        log('done',len(hs)+1,len(hs)+1)
if __name__=='__main__':
    layout=layout42();p=protocol(sys.argv[1],SPEC,['blocks'],['paths'])
    p.update(rows=layout[1].tolist(),nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[2]])),.10))
    require(p['nominal']['pass'],'power')
    gpu(p,run,layout)
