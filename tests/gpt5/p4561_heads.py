"""P4561 edge-level head ablations and mechanism rescue. Three distinct trajectories packed for linear maps."""
from p4561_base import *
ALL=set(range(40))
def layout():
    out=[];names=[];heads=ranks()
    def arm(label,x=(),y=()):
        names.append(label)
        out.append([[i in z for i in range(40)]for z in [x,y]])
    arm('F');arm('off0',ALL);arm('off2',(),ALL);arm('off02',ALL,ALL)
    for l in [0,2]:
        a,b,c,d=heads[l][:4]
        for key,active in [(f'H{a}',{a}),(f'H{b}',{b}),('pair',{a,b}),('ctrl',{c,d})]:
            for tag,z in [('cut',active),('save',ALL-active)]:
                arm(f'{tag}{l}_{key}',z if l==0 else (),z if l==2 else ())
    for j,key in [(0,'pair'),(2,'ctrl')]:
        x,y=[set(heads[l][j:j+2])for l in (0,2)]
        arm('cut02_'+key,x,y);arm('save02_'+key,ALL-x,ALL-y)
    return names,np.array(out,bool)
START=18;T=20
def forward(t,net,layer,state,rot,mask,context,pattern):
    # [8,3,20,d] row, branch, local time; before SDPA restore original 64 source positions.
    x=pad(t,state.flatten(1,2));q,k,v=net.qkv(layer,x,rot)
    def split(y):return y[:,:,:60].reshape(8,40,3,T,128).transpose(1,2).transpose(2,3).contiguous().flatten(0,1).transpose(1,2)
    def merge(c,y):return t.cat([c[:,:,:START],split(y),c[:,:,START+T:]],2).transpose(1,2).contiguous().transpose(1,2)
    q=split(q);k=merge(context[0],k);v=merge(context[1],v)
    f=masked_output(t,layer,q,k,v,mask[0])
    if pattern is not None:
        g=masked_output(t,layer,q,k,v,mask[1])
        f=t.where(pattern,g,f)
    h=f.transpose(1,2).reshape(8,60,5120)
    y=x+layer.self_attn.o_proj(pad(t,h))
    z=y+layer.mlp(layer.post_attention_layernorm(y))
    return z[:,:60].reshape(8,3,T,5120).contiguous()
def assay(t,layer,ctx,mask):
    q,k,v=ctx
    # Save each component's local norm and earlier-name attention mass without scoring downstream labels.
    f=masked_output(t,layer,q,k,v,mask[0])
    g=masked_output(t,layer,q,k,v,mask[1])
    sl=slice(START,START+T)
    diff=f[:,:,sl].float()-g[:,:,sl].float()
    w=layer.self_attn.o_proj.weight.float().view(5120,40,128).transpose(0,1)
    gram=w.transpose(1,2)@w
    energy=((diff@gram)*diff).sum((-1,-2))
    A=((q[:,:,sl].float()@k.float().transpose(2,3))*layer.self_attn.scaling).masked_fill(~mask[0][:,:,sl],-t.inf).softmax(-1)
    mass=(A*(mask[0]&~mask[1])[:,:,sl]).sum((-1,-2))
    return f,t.stack([energy,mass],-1)
def run(p,d):
    names,code=layout();a,rows=inputs();n=len(rows)
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=packed(t,net,old,rows)
        angle=tuple(t.nn.functional.pad(z[:,START:START+T].repeat(1,3,1),(0,0,0,4))for z in rot)
        masks=t.tensor(code,device='cuda')
        patterns={(l,i):masks[i*3:i*3+3,l//2].repeat(8,1)[:,:,None,None] for l in (0,2)for i in range(8)}
        blocks=[]
        for x,k,_ in batches:
            cut=maskset(t,k,m)[1]
            mm=[z[:,:,START:START+T].repeat_interleave(3,0)for z in [m,cut]]
            tail=pad(t,x)[:,None,START:START+T].expand(-1,3,-1,-1)
            where=positions(t,k,START+T)[0][:,START:]
            blocks.append([x,k,where,cut,mm,[tail]*8])
        del batches
        energy=t.zeros((2,n,40,2),device='cuda')
        replay=t.zeros((40,len(blocks)),device='cuda',dtype=t.int32)
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,r in enumerate(blocks):
                    s,k,where,cut,mm,branches=r
                    x=pad(t,s)
                    q,K,V=net.qkv(layer,x,rot)
                    if l in [0,2]:f,energy[l//2,8*j:8*j+8]=assay(t,layer,(q,K,V),(m,cut))
                    else:f=masked_output(t,layer,q,K,V,m)
                    y=finish(t,layer,x,f)
                    if j==0:require(t.equal(y,old.apply(layer,x,m,rot)),'native')
                    r[0]=y[:,:s.shape[1]].contiguous()
                    context=(K.repeat_interleave(3,0),V.repeat_interleave(3,0))
                    for i in range(len(branches)):
                        branches[i]=forward(t,net,layer,branches[i],angle,mm,context,patterns.get((l,i)))
                    replay[l,j]=((branches[0][:,0]!=y[:,START:START+T])&(t.arange(T,device='cuda')[None,:,None]+START<=k[:,7,None,None])).sum()
                require(not replay[l].any().item(),'branch replay '+str(l))
                if l+1 in [4,8,12,16,20]:
                    pool=np.lib.format.open_memmap(d/('pool'+str(l+1)+'.npy'),mode='w+',dtype='float32',shape=(n,len(names),5120))
                    for part in range(8):
                        h=t.cat([(r[5][part].float()*r[2][:,None,:,None]).sum(2)for r in blocks])
                        pool[:,3*part:3*part+3]=h.cpu().numpy()
                    pool.flush()
                    if l+1>=8:require(np.allclose(pool[:,0],gallery(l+1),atol=1.e-5,rtol=1.e-6),'pool')
                    del pool
                log('B'+str(l),l+1,41)
                if l<20:check_write(d,3400*2**20)
        h=t.cat([t.cat([q[ii,:,r[1][:,7]-START]for q in r[5]],1)for r in blocks])
        del blocks,branches,r
        s=p56.score56(t,net,h,log)
        v=dict(score=s,head=energy.cpu().numpy(),cut=code,replay=replay.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**v)
        require(np.array_equal(s[:,0],baseline()[:,0]),'native F')
        b=p60.field('edge');idx=b['take'].ravel()
        require(np.array_equal(s[idx][:,[1,2]],b['score'].reshape(-1,13,15)[:,[1,3]]),'old cut0,2')
        mono=np.array([r['pos'][4]==r['pos'][5]for r in rows])
        require((s[mono]==s[mono,:1]).all()and all(np.isfinite(u).all()for u in v.values()),'null')
if __name__=='__main__':
    names,C=layout()
    spec=dict(SPEC,cuda=True,budgetMiB=4500,arms=names,masks=C.tolist(),
        method='Pre-nominated by P4560 B0 H14/10 and B2 H19/16; controls next ranked B0 H18/12 and B2 H15/28. At name positions remove earlier-name access in specified attention heads, renormalize, all later computations live. Save restores only target heads in same-block all-head link cut; joint in both. Local energy at clean F. No whole-head zeros, no weight edits. Compare individual and pair ablation, rescue and interaction to active count controls. Bit replay F and P4560 matched single-layer cuts. Keep FP32 name sums to recompute fixed gallery. No cue/gold in interventions.',
        criteria='For each layer D=species contrast in centered 11-hue scores. Damage normalized to full layer cut, rescue G to F relative to that cut. Primary 853 F-perfect same hue pairs; paired family lower bounds >0 both damage and rescue over same-count control on both forms; interaction separate, no necessity from damage alone. Fresh-to-nomination subset and prior-exposed pilot kept separate. Strict 42 query only: fixed F candidate gallery and clean OTHER training fold mean at hs16 AND hs20 require paired positive loss/rescue for identity. Context H=focus contrast, report per-owner and interaction separately. Energy controls secondary. Inspect SABR8 CEGR7 CRNI RARE3 without selection credit.')
    gpu(protocol('heads',spec,['heads']),run)
