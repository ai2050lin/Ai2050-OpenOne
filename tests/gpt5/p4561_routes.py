"""Per-position W_O dose control and opposite-focus routing controls for P4561."""
from p4561_heads import *
EXTRA=['prefixName','prefixPair','prefixCtrl','prefixTail','prefixBoth','queryName','doseCut','doseCtrl','doseSave','doseSaveCtrl']
ARMS=['F']+[key+str(l) for l in [0,2]for key in EXTRA]+['nameKV2','nameAll2','toTail2']
def prepare(t,layer,l,ctx,m,cut,k,ii,hset):
    q,K,V=ctx;sl=slice(START,START+T)
    def get(q,k,v,mask=m):return masked_output(t,layer,q,k,v,mask)[:,:,sl]
    f=get(q,K,V);g=get(q,K,V,cut)
    other=ii^1
    name,_,tail=positions(t,k,START+T)
    name=name[:,None,sl,None];tail=tail[:,None,sl,None]
    def pre(x):return t.cat([x[other,:,:START],x[:,:,START:]],2).transpose(1,2).contiguous().transpose(1,2)
    def obj(x):
        take=positions(t,k,64)[0][:,None,:,None]
        return t.where(take,x[other],x).transpose(1,2).contiguous().transpose(1,2)
    out={};post=get(q,pre(K),pre(V));query=get(q[other],K,V)
    def put(key,h,cond):
        out[ARMS.index(key+str(l))]=t.where(cond,h,f)
    put('prefixName',post,name);put('prefixPair',post,name&hset[0]);put('prefixCtrl',post,name&hset[1])
    put('prefixTail',post,tail);put('prefixBoth',post,name|tail);put('queryName',query,name)
    if l==2:
        val=get(q,obj(K),obj(V))
        put('nameKV',val,name);put('nameAll',f[other],name);put('toTail',val,tail)
    delta=[(g.float()-f.float())*z for z in hset]
    def mag(x):return t.nn.functional.linear(x.transpose(1,2).reshape(8,T,5120),layer.self_attn.o_proj.weight.float()).norm(dim=-1)
    size=[mag(z)for z in delta];target=t.minimum(*size);audit=[]
    for i,z in enumerate(delta):
        u=z*(target/size[i].clamp_min(1.e-20))[:,None,:,None]
        a=(f.float()+u).bfloat16();b=(g.float()-u).bfloat16()
        put(['doseCut','doseCtrl'][i],a,name);put(['doseSave','doseSaveCtrl'][i],b,name)
        audit.append(t.stack([size[i],mag(u),mag(a.float()-f.float()),mag(b.float()-g.float())],-1))
    return out,t.stack(audit,1)
def forward(t,net,layer,state,rot,mask,context,pattern):
    # [8,3,20,d] row, branch, local time; before SDPA restore original 64 source positions.
    x=pad(t,state.flatten(1,2));q,k,v=net.qkv(layer,x,rot)
    def split(y):return y[:,:,:60].reshape(8,40,3,T,128).transpose(1,2).transpose(2,3).contiguous().flatten(0,1).transpose(1,2)
    def merge(c,y):return t.cat([c[:,:,:START],split(y),c[:,:,START+T:]],2).transpose(1,2).contiguous().transpose(1,2)
    q=split(q);k=merge(context[0],k);v=merge(context[1],v)
    f=masked_output(t,layer,q,k,v,mask[0])
    if pattern:
        f=f.reshape(8,3,40,T,128).clone()
        for key,value in pattern.items():f[:,key]=value
        f=f.flatten(0,1)
    h=f.transpose(1,2).reshape(8,60,5120)
    y=x+layer.self_attn.o_proj(pad(t,h))
    z=y+layer.mlp(layer.post_attention_layernorm(y))
    return z[:,:60].reshape(8,3,T,5120).contiguous()
def run(p,d):
    names=ARMS;a,rows=inputs();n=len(rows)
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=packed(t,net,old,rows)
        angle=tuple(t.nn.functional.pad(z[:,START:START+T].repeat(1,3,1),(0,0,0,4))for z in rot)
        sets={l:[t.tensor([i in pair for i in range(40)],device='cuda')[None,:,None,None]
            for pair in [ranks()[l][:2],ranks()[l][2:4]]]for l in [0,2]}
        blocks=[]
        for x,k,_ in batches:
            require(t.equal(k,k[ii^1]),'paired lengths')
            cut=maskset(t,k,m)[1]
            mm=[z[:,:,START:START+T].repeat_interleave(3,0)for z in [m,cut]]
            tail=pad(t,x)[:,None,START:START+T].expand(-1,3,-1,-1)
            where=positions(t,k,START+T)[0][:,START:]
            blocks.append([x,k,where,cut,mm,[tail]*8])
        del batches
        energy=t.zeros((2,n,2,T,4),device='cuda')
        replay=t.zeros((40,len(blocks)),device='cuda',dtype=t.int32)
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,r in enumerate(blocks):
                    s,k,where,cut,mm,branches=r
                    x=pad(t,s)
                    q,K,V=net.qkv(layer,x,rot)
                    values={}
                    if l in sets:values,energy[l//2,8*j:8*j+8]=prepare(t,layer,l,(q,K,V),m,cut,k,ii,sets[l])
                    f=masked_output(t,layer,q,K,V,m)
                    y=finish(t,layer,x,f)
                    if j==0:require(t.equal(y,old.apply(layer,x,m,rot)),'native')
                    r[0]=y[:,:s.shape[1]].contiguous()
                    context=(K.repeat_interleave(3,0),V.repeat_interleave(3,0))
                    for i in range(len(branches)):
                        branches[i]=forward(t,net,layer,branches[i],angle,mm,context,{key%3:v for key,v in values.items()if key//3==i})
                    replay[l,j]=((branches[0][:,0]!=y[:,START:START+T])&(t.arange(T,device='cuda')[None,:,None]+START<=k[:,7,None,None])).sum()
                require(not replay[l].any().item(),'branch replay '+str(l))
                log('B'+str(l),l+1,41)

        h=t.cat([t.cat([q[ii,:,r[1][:,7]-START]for q in r[5]],1)for r in blocks])
        del blocks,branches,r
        s=p56.score56(t,net,h,log)
        v=dict(score=s,dose=energy.cpu().numpy(),replay=replay.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**v)
        require(np.array_equal(s[:,0],baseline()[:,0])and np.array_equal(s[:,0],s[:,names.index('queryName0')]),'F or causal Q null')
        e=v['dose'];require(np.allclose(e[:,:,0,:,1],e[:,:,1,:,1],atol=1e-6,rtol=1.e-5),'magnitude')
        post=(e[...,2:]**2).sum((1,3))
        require(np.allclose(post[:,0],post[:,1],rtol=.03)and all(np.isfinite(u).all()for u in v.values()),'dose imbalance')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,budgetMiB=256,arms=ARMS,
        method='Separate single-layer trials at B0 and B2, suffix fully live. Name or post-name positions take other focus prefix K,V only, or only the name positions take Q, name K,V (including self), or all attention outputs for the name. toTail2 reads opposite name K,V at suffix queries. All swaps same name same positions. B0 Q null. Prefix pair/ctrl only at name. Repeat actual cut and save in attenuated form: scale each pair action to smaller projected W_O norm per row and position before BF16 roundtrip, check aggregate squared norm imbalance within 3% after rounding. Sole change to F per intervention, no next step labels used.',
        criteria='D score paired candidate excess cut and rescue for equal dose, 853 F perfect and subset excluding P4560 83 pairs. Separate both naming forms. For H report shift toward reverse normalized to full reversal, projected reversal, error vs own focus. Positive lower bound for gain vs competitor on both forms to order them, never call collapse reversal. Joint prefixName + prefixTail compared with prefixBoth in vector space. 260 F perfect primary. Strict subset secondary. Q0 bit null and F bit exact.')
    gpu(protocol('routes',spec,['routes','heads'],['heads']),run)
