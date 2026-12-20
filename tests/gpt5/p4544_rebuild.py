"""After removing the initial difference at C, clamp only changed-name edges into C at B1..10."""
from p4544_driver import *
import p4544_driver as driver
NAMES=['F','W','P','restore','startAB','late','none','early','K','V','fromA','fromB','only1','only2','only3','noMLP']
DESIGN=dict(SCOPE44,arms=NAMES,cuda=True,seconds=3000,
 hypothesis='Follow-up to routes on same exposed data. Does C recover from repeated direct inputs from changed positions, a single early transfer, or local MLP activity? Measure regeneration at hs4 and hs11, plus terminal and final differences relative to startAB-none. No claim of memory location.',
 protocol='All arms after controls start at hs1 donor A,B and recipient C. For C queries only, earlier A/B edges have natural current K,V or substitute unmodified recipient K,V at those positions. late enables change only B4 onward, early only B1..3. none never. K or V allow just the indicated channel B1..10. fromA or fromB permits original K,V on the named group only, other group pinned for C. only1..3 allow changed K,V just at one block. noMLP keeps all attention live but pins the C MLP writes to baseline. B11 C writes cannot reach terminal by the cutoff. All other queries, including terminal, follow the common driver. fromB can inherit A. No change to input text, score adjustment or weights.',
 gates='Require F/W/P/restore match P4542, startAB matches routes, late matches clear4 and C zero at none. For 354 C-present primary aliases either K or V dominance requires lower>.5 conditional recovery, other upper<.5 at hs4, hs11 and both final readouts for both orders. Early or late dominance same rule at hs11 and final. Single and noMLP compare both to full regeneration and W, no tuning. All secondary on exposed data. Record same-color effects independently.')
def initial(t,net,layer,x,mask,rot,kk,ii,fit,abc,span):
    loc=ii[:,None];sub=kk[:,:-1];peer=ii^1
    q,k,v,h,b,op,fn=parts(t,net,layer,x,mask,rot)
    y=x+op(h);m=fn(y)[3];F=y+m
    require(t.equal(F,layer(x,attention_mask=mask,position_embeddings=rot,use_cache=False)),'B0')
    u=x+op(b)
    f=F[loc,sub];w=F[peer[:,None],sub];p=(u+fn(u)[3])[peer[:,None],sub]
    restore=(u+m)[peer[:,None],sub]
    c=abc[2].gather(1,sub)
    start=t.where(c[...,None],f,w)
    rows=t.cat([t.stack([f,w,p,restore],1),start[:,None].expand(-1,12,-1,-1)],1)
    last=F[ii,kk[:,-1]][:,None,None].expand(-1,len(NAMES),-1,-1)
    return t.cat([rows,last],2),dict(c=c)
def prepare_step(t,y,l,sel):
    step.info=l,sel
def step(t,net,layer,y,x,mask,rot,slots,ii,vlink=None):
    # Compress only independent linear/MLP work. SDPA still sees the original 64 token causal mask and angles.
    if slots.shape[1]==1:return runner.step(t,net,layer,y,x,mask,rot,slots,ii,vlink)
    l,(a,b,c)=step.info
    # Measure C relative to the fully live startAB vs no cross-input, in addition to W vs F.
    e=y[:,:,:-1].float()-y[:,6:7,:-1].float()
    target=e[:,4:5]
    step.records[l-1].append((t.stack([sq(target-e),sq(e),dot(e,target)],-1)*c[:,None,:,None]).sum(2))
    w=slots.shape[1];loc=ii[:,None];A=len(NAMES)
    require(w==a.shape[1]+1 and vlink is None,'positions')
    agree=t.nn.functional.pad(c,(0,1))
    def restrict(s,keys,values,q,out):
        # For queries at C only, suppress changed A/B keys or values by replacing with recipient K,V.
        zeros=t.zeros_like(a);both=a|b
        ks=[];vs=[]
        for name in NAMES[s:s+8]:
            off=(name=='none' or name=='late' and l<=3 or name=='early' and l>3 or
                 name in ('only1','only2','only3') and name!='only'+str(l))
            shared=both if off else b if name=='fromA' else a if name=='fromB' else zeros
            ks.append(both if name=='V' else shared)
            vs.append(both if name=='K' else shared)
        def patch(M,base,flags):
            full=t.zeros((64,64),device='cuda',dtype=t.bool)
            full[row[:,None],pos[:,:-1]]=t.cat(flags)
            return t.where(full[:,None,:,None],base.repeat(8,1,1,1),M)
        key=patch(keys,k,ks);val=patch(values,v,vs)
        alt=t.nn.functional.scaled_dot_product_attention(q,key,val,attn_mask=mask.repeat(8,1,1,1),scale=layer.self_attn.scaling)
        return t.where(agree.repeat(8,1)[:,:,None,None],alt[row[:,None],:,pos],out[row[:,None],:,pos])
    def expand(a):
        a=a.flatten(1,2)
        return t.nn.functional.pad(a,(0,0,0,(-a.shape[1])%64)).reshape(-1,64,a.shape[-1])
    def undo(a):return a.reshape(8,-1,a.shape[-1])[:,:A*w].reshape(8,A,w,-1)
    ang=tuple(expand(z[loc,slots][:,None].expand(-1,A,-1,-1))for z in rot)
    proj=expand(y)
    def apply(f,Y):return t.cat([f(part)for part in Y.split(8)])
    packs=[net.qkv(layer,proj[i:i+8],tuple(v[i:i+8] for v in ang)) for i in range(0,len(proj),8)]
    Q,K,V=[t.cat(args)for args in zip(*packs)]
    def seq(x):return undo(x.transpose(1,2).flatten(2)).reshape(8,A,w,40,128)
    Q,K,V=map(seq,(Q,K,V))
    _,k,v=net.qkv(layer,x,rot)
    row=t.arange(64,device='cuda');pos=slots.repeat(8,1)
    def take(a,s):return a[:,s:s+8].transpose(0,1).reshape(64,w,40,128)
    def fill(a,b,s):
        z=a.repeat(8,1,1,1);z[row[:,None],:,pos]=take(b,s);return z
    hs=[]
    for s in range(0,A,8):
        q=fill(k,Q,s);keys=fill(k,K,s);values=fill(v,V,s)
        if vlink is not None:
            val,kpos,h=vlink
            if s==0:require(t.equal(val[:,0],v[ii,h,kpos]),'natural V')
            values[row,h,kpos.repeat(8)]=val[:,s:s+8].transpose(0,1).reshape(64,128)
        out=t.nn.functional.scaled_dot_product_attention(q,keys,values,attn_mask=mask.repeat(8,1,1,1),scale=layer.self_attn.scaling)
        z=restrict(s,keys,values,q,out)
        hs.append(z.view(8,8,w,5120).transpose(0,1))
    u=y+undo(apply(layer.self_attn.o_proj,expand(t.cat(hs,1))))
    m=undo(apply(lambda r:layer.mlp(layer.post_attention_layernorm(r)),expand(u)))
    m[:,15]=t.where(agree[...,None],m[:,0],m[:,15])
    ans=u+m
    require(t.equal(ans[:,6][agree],ans[:,0][agree]),'no signal at C')
    return ans

def collect(p,d,layout):
    step.records=[[]for _ in range(11)]
    driver.run(p,d,layout,initial,prepare_step)
    import torch as t
    np.save(d/'conditional.npy',t.stack([t.cat(v)for v in step.records]).cpu().numpy())
if __name__=='__main__':
    p=protocol('rebuild',DESIGN,['driver','rebuild'],['routes','scores','prior'])
    layout=layout42()
    p.update(rows=layout[1].tolist(),nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[2]])),.10))
    require(p['nominal']['pass'],'power')
    previous=driver.step,runner.ARMS
    try:
        driver.step=step
        driver.ARMS=runner.ARMS=NAMES
        gpu(p,collect,layout)
    finally:driver.step,runner.ARMS=previous
