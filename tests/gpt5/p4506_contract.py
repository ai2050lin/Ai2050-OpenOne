"""Isolated CPU fixtures for index/shape tests. Never substitute for Qwen observations."""
from types import SimpleNamespace
import torch as t
import p4506_replay as retry,p4506_value as v
import p4506_intersection as ex
a=retry.tr
def headfixture():
    t.manual_seed(4506)
    w=t.randn(32,5120)
    for dtype in (t.float,t.bfloat16):
        x=t.randn(8,32,5120).to(dtype)
        target=t.randn(8,5120).to(t.bfloat16)
        for block,h,mask in [(28,6,1),(30,5,4)]:
            y=x.clone();s=[]
            a.intervene(t,y,target,w,block,s)
            for m in range(16):
                z=x[:,16+m].clone()
                for j in range(2):
                    d=slice((h+j)*128,(h+j+1)*128)
                    if m&(mask<<j):z[:,d]=target[:,d].to(dtype)
                assert t.equal(y[:,16+m],z)
            for raw,_,_,after in [t0.T for t0 in s]:
                assert ((raw-after).abs()/raw).max()<(.02 if dtype==t.bfloat16 else 1.e-4)
def fixture():
    t.manual_seed(4506)
    P=59;cut=56;pa=t.arange(8)^2
    K,V,alt=[t.randn(8,8,64,128) for _ in range(3)]
    Q,ke,ve=[t.randn(8,40,32,128) for _ in range(3)]
    cfg=SimpleNamespace(scaling=128**-.5,o_proj=lambda x:x)
    layer=SimpleNamespace(self_attn=cfg,mlp=t.zeros_like,post_attention_layernorm=lambda x:x)
    net=SimpleNamespace(G=5,qkv=lambda *args:(Q,ke,ve))
    mask=t.ones(8,1,64,64,dtype=t.bool).tril()
    for j in range(8):mask[j,:,:,:18+j]=False
    cache=[(K,V,alt[:,:,cut:-1],cut,P)]
    meta=[(mask,(t.zeros(8,64,128),)*2)]
    kv=lambda x:x.repeat_interleave(5,1)
    for layer_id in [25,30,37]:
        scheme=t.tensor(v.masks(layer_id))
        out=v.extend(t,net,layer,t.zeros(8,32,5120),meta,cache,layer_id,scheme).view(8,32,40,128)
        for i in range(32):
            k=kv(K);x=kv(V)
            if i not in (0,3):k[:,:,cut:-1]=kv(alt)[:,:,cut:-1]
            for g in range(8):
                for pos in range(cut,63):
                    if not scheme[i,int(pos!=P),g]:
                        x[:,5*g:5*g+5,pos]=V[pa,g,pos,None]
            k[:,:,-1]=ke[:,:,i];x[:,:,-1]=ve[:,:,i]
            ref=t.nn.functional.scaled_dot_product_attention(Q[:,:,i:i+1],k,x,attn_mask=mask[:,:,-1:])[:,:,0]
            assert t.allclose(out[:,i],ref,rtol=1e-4,atol=1e-5)
        k=kv(K);k[:,:,cut:-1]=kv(alt)[:,:,cut:-1]
        h=v.column_energy(t,cfg,Q[:,:,1],ke[:,:,1],k,kv(V),pa,mask,cut)
        k[:,:,-1]=ke[:,:,1];x=kv(V);x[:,:,-1]=ve[:,:,1]
        def read(u):return t.nn.functional.scaled_dot_product_attention(Q[:,:,1:2],k,u,attn_mask=mask[:,:,-1:])[:,:,0]
        z=x.clone();z[:,:,cut:-1]=x[pa,:,cut:-1]
        assert t.allclose(h,(read(x)-read(z)).reshape(8,5120),rtol=1e-4,atol=1e-5)
        grid=t.tensor(ex.masks(layer_id))
        out=ex.extend(t,net,layer,t.zeros(8,32,5120),meta,cache,layer_id,grid).view(8,32,40,128)
        axes=t.arange(8)
        for beg in range(0,32,6):
            end=min(32,beg+6);sl=slice(beg,end)
            buf=kv(V)[None].repeat(end-beg,1,1,1,1)
            ex.route(t,sl,buf,kv(V),grid,cut,P,axes)
            for i in range(beg,end):
                k=kv(K);x=kv(V)
                if i not in (0,3):k[:,:,cut:-1]=kv(alt)[:,:,cut:-1]
                for g in range(8):
                    for pos in range(cut,63):
                        flip=grid[i,int(pos!=P),g]
                        x[:,5*g:5*g+5,pos]=V[axes^flip,g,pos,None]
                assert t.equal(buf[i-beg],x)
                k[:,:,-1]=ke[:,:,i];x[:,:,-1]=ve[:,:,i]
                ref=t.nn.functional.scaled_dot_product_attention(Q[:,:,i:i+1],k,x,attn_mask=mask[:,:,-1:])[:,:,0]
                assert t.allclose(out[:,i],ref,rtol=1e-4,atol=1e-5)
if __name__=='__main__':
    t.set_num_threads(2);headfixture();fixture()
    print('CPU implementation fixtures only: head masks, matched residual norms, 96 suffix and 96 intersection paths, V-column identity passed')
