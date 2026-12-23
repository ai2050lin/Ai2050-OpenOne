"""Close P4561 without repeating first20 and isolate each post-name query."""
from p4563_base import *
START=18
T=20
def depth(l):return (l>=8)+(l>=20)
def paths():
    labels=['F','acName','acTail','bcName','bcTail','abBoth','acBoth','bcBoth']+['q'+str(j)for j in range(1,8)]
    rules=[[[tag.endswith(('Name','Both')) and c in tag[:2],tag.endswith(('Tail','Both')) and c in tag[:2]]for c in 'abc']for tag in labels]
    return labels,np.array(rules,bool)
def forward(t,net,layer,state,rot,mask,context,pattern):
    # [8,3,20,d] row, branch, local time; before SDPA restore original 64 source positions.
    x=pad(t,state.flatten(1,2));q,k,v=net.qkv(layer,x,rot)
    def split(y):return y[:,:,:60].reshape(8,40,3,T,128).transpose(1,2).transpose(2,3).contiguous().flatten(0,1).transpose(1,2)
    def merge(c,y):return t.cat([c[:,:,:START],split(y),c[:,:,START+T:]],2).transpose(1,2).contiguous().transpose(1,2)
    q=split(q);k=merge(context[0],k);v=merge(context[1],v)
    f=masked_output(t,layer,q,k,v,mask[0])
    if pattern is not None:
        sel,invert=pattern
        def swap(z):return t.cat((z[invert,:,:START],z[:,:,START:]),2).transpose(1,2).contiguous().transpose(1,2)
        f=t.where(sel,masked_output(t,layer,q,swap(k),swap(v),mask[0]),f)
    h=f.transpose(1,2).reshape(8,60,5120)
    y=x+layer.self_attn.o_proj(pad(t,h))
    z=y+layer.mlp(layer.post_attention_layernorm(y))
    return z[:,:60].reshape(8,3,T,5120).contiguous()
def run(p,d):
    names,code=paths();a,rows=inputs();n=len(rows)
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=packed(t,net,old,rows)
        angle=tuple(t.nn.functional.pad(z[:,START:START+T].repeat(1,3,1),(0,0,0,4))for z in rot)
        opposite=t.arange(24,device='cuda').reshape(8,3)[ii^1].flatten()
        lookup=t.tensor(code,device='cuda')
        count=len(names)//3
        blocks=[]
        for x,k,_ in batches:
            require(t.equal(k,k[ii^1])and t.equal(x[:,START:],x[ii^1,START:]),'inputs')
            cut=m
            mm=[z[:,:,START:START+T].repeat_interleave(3,0)for z in [m,cut]]
            tail=pad(t,x)[:,None,START:START+T].expand(-1,3,-1,-1)
            where=positions(t,k,START+T)[0][:,START:]
            select=(where[:,None,None,:]&lookup[None,:,:,0,None])|(~where[:,None,None,:]&lookup[None,:,:,1,None])
            require(t.equal(k[:,7]-k[:,5],t.full_like(k[:,5],7)),'suffix')
            tick=t.arange(T,device='cuda')[None,:]+START-k[:,5:6]
            select[:,8:]=tick[:,None,None,:]==t.arange(1,8,device='cuda')[None,:,None,None]
            blocks.append([x,k,select,cut,mm,[tail]*count])
        del batches
        checks=t.zeros((40,len(blocks)),device="cuda",dtype=t.int32)
        replay=t.zeros((40,len(blocks)),device='cuda',dtype=t.int32)
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,r in enumerate(blocks):
                    s,k,where,cut,mm,branches=r
                    x=pad(t,s)
                    q,K,V=net.qkv(layer,x,rot)
                    f=masked_output(t,layer,q,K,V,m)
                    y=finish(t,layer,x,f)
                    if j==0:require(t.equal(y,old.apply(layer,x,m,rot)),'native')
                    r[0]=y[:,:s.shape[1]].contiguous()
                    context=(K.repeat_interleave(3,0),V.repeat_interleave(3,0))
                    for i in range(len(branches)):
                        # lookup is [arm,window,which]. Paths implemented with prefix KV only.
                        sl=where[:,i*3:i*3+3,depth(l)].reshape(24,1,T,1)
                        branches[i]=forward(t,net,layer,branches[i],angle,mm,context,(sl,opposite))
                    replay[l,j]=((branches[0][:,0]!=y[:,START:START+T])&(t.arange(T,device='cuda')[None,:,None]+START<=k[:,7,None,None])).sum()
                    checks[l,j]=((branches[0][:,2]!=y[:,START:START+T])&(t.arange(T,device='cuda')[None,:,None]+START<=k[:,5,None,None])).sum()
                require(not checks[l].any().item(),'suffix does not change name '+str(l))
                require(not replay[l].any().item(),'branch replay '+str(l))
                log('B'+str(l),l+1,41)

        h=t.cat([t.cat([q[ii,:,r[1][:,7]-START]for q in r[5]],1)for r in blocks])
        del blocks,branches,r
        s=p56.score56(t,net,h,log)
        v=dict(score=s,program=code,replay=replay.cpu().numpy(),invisible=checks.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**v)
        require(np.array_equal(s[:,0],baseline()[:,0]),'native replay')
        require(all(np.isfinite(q).all()for q in v.values()),'finite')
if __name__=='__main__':
    labels,code=paths()
    spec=dict(SPEC,cuda=True,budgetMiB=128,arms=labels,program=code.tolist(),
        method='Same P4561 1336 rows and packed SDPA. Only change pre-name K/V to same species and same name, opposite focus. AC and BC on name or suffix, AB AC BC simultaneous. q1..7 only at selected query relative to name end for every layer. All subsequent states live. F bit replay and no change to earlier name in AC Tail.',
        criteria='P4561 factor denominator unchanged. H per owner vs DH species contrasts on F-correct both names. G=1-SSE(arm,opposite)/SSE(F,opposite); also projection and norm. Check how adding C to A or B changes G and how removing one window affects full switch. Report all 7 split by name type with whole-family intervals. No claims of causation by color storage; prioritize subsequent work only if both forms agree.')
    gpu(protocol('window',spec,['window'],['material']),run)
