"""P4557 follow-up. Roll forward predicted name states without clean access; decompose two feedback routes."""
from p4557_gates import compute,maskset
from p4557_base import *
ARMS='local roll256 roll64 active256 frozenQKV noMLPcarry'.split()
def step(t,net,layer,c,cut,m,rot,ii,loc,ok,branches):
    yc,pc,_,_,zc,_,_,local=compute(t,net,layer,c,cut,rot,m)
    def gather(v):return v[ii[:,None],loc].float()
    def attention(h):
        return project(masked_output(t,layer,*net.qkv(layer,h,rot),m),layer)
    base=gather(zc);orig=gather(yc)-gather(pc)
    frozen=attention(c)
    def top(z,k):return z.abs().topk(k,-1).indices
    act=top(base,256)
    update=[];stats=[];xs=[]
    for j,mode in enumerate(ARMS):
        if j==0:
            changes=gather(local)-base
        else:
            h=c.clone()
            if branches is not None:h[ii[:,None],loc]=branches[:,j]
            p=h+(frozen if mode=='frozenQKV'else attention(h))
            mlp=layer.mlp;r=layer.post_attention_layernorm(p)
            products=mlp.act_fn(mlp.gate_proj(r))*mlp.up_proj(r)
            changes=gather(products)-base
            xs.append(gather(p))
        ix=act if mode=='active256'else top(changes,64 if mode=='roll64'else 256)
        update.append(t.zeros_like(changes).scatter_(-1,ix,changes.gather(-1,ix)))
    z=t.stack(update,1)
    # Original gates uses seven BF16 streams with the local prediction second.
    padded=t.cat([(gather(local)-base)[:,None],z],1)
    residual=layer.mlp.down_proj(padded.bfloat16()).float()[:,1:]*ok[:,None,:,None]
    nextp=t.stack([gather(pc),*xs],1)
    y=nextp+orig[:,None]+residual
    y[:,-1]=nextp[:,-1]+orig
    y=t.where(ok[:,None,:,None],y,gather(yc)[:,None]).bfloat16()
    return yc,y,residual,z
def run(p,d):
    mat=doc();t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        chunks,m,rot=packed(t,net,old,mat['rows']);blocks=[]
        for x,k,_ in chunks:
            loc=k[:,4:5]+t.arange(10,device='cuda')
            valid=(loc>k[:,4:5])&(loc<=k[:,5:6])
            blocks.append([[x,x],positions(t,k,x.shape[1])[0],k,maskset(t,k,m)[1],loc,valid,None,None])
        del chunks
        log('prepared',1,41)
        refenergy=field('gates')['stats'][...,17]
        data=t.empty((8,len(blocks),8,len(ARMS),6),device='cuda')
        for l in range(40):
            with net.block(l)as layer:
                for j,r in enumerate(blocks):
                    states,name,k,block,loc,ok,acc,feedback=r;w=name.shape[1]
                    if l<8:
                        c=pad(t,states[0])
                        cy,r[7],v,z=step(t,net,layer,c,block,m,rot,ii,loc,ok,feedback)
                        # Reference used only AFTER predicting, never passed into the step.
                        f=pad(t,states[1]);fy,fp,fz=compute(t,net,layer,f,m,rot)
                        _,pc,zc=compute(t,net,layer,c,block,rot)
                        def pick(h):return h[ii[:,None],loc].float()[:,None]
                        true=pick(fz)-pick(zc)
                        real=pick(fy)-pick(fp)-pick(cy)+pick(pc)
                        def ss(x):return (x.square().sum(-1)*ok[:,None]).sum(-1).expand(-1,len(ARMS))
                        oracle=true.abs().topk(256,-1).indices.expand(-1,len(ARMS),-1,-1)
                        overlap=((z.gather(-1,oracle)!=0).sum(-1)*ok[:,None]).sum(-1)
                        data[l,j]=t.stack([ss(real),ss(real-v),ss(true),ss(true-z),ss(v),overlap],-1)
                        r[6]=v if acc is None else acc+v
                        r[0]=[a[:,:w].contiguous()for a in (cy,fy)]
                        continue
                    if l==8:
                        c=pad(t,states[0]);start=c[ii[:,None],loc].float();states=[]
                        for h in range(acc.shape[1]):
                            x=c.clone();x[ii[:,None],loc]=(start+acc[:,h]).bfloat16()
                            states.append(x[:,:w].contiguous())
                        r[6]=r[7]=None
                    r[0]=[old.apply(layer,pad(t,x),m,rot)[:,:w].contiguous()for x in states]
                if l<8:require(np.array_equal(data[l,:,:,0,4].cpu().numpy(),refenergy[l]),'same local energy B'+str(l))
                if l==15:res=gram(t,blocks,len(ARMS),mat)
                log('B'+str(l),l+1,41)
        E=t.cat([t.stack([x[ii,r[2][:,-1]]for x in r[0]],1)for r in blocks])
        score=p56.score56(t,net,E,log).reshape(-1,2,2,len(ARMS),15)
        res.update(score=score,stats=data.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**res)
        base=field('gates')
        require(np.array_equal(score[...,0,:],base['score'][...,4,:]),'same local scores')
        require(np.allclose(res['sim'][0],base['sim'][4],atol=2.e-5,rtol=0),'same local geometry')
        require(all(np.isfinite(v).all()for v in res.values()),'finite')
if __name__=='__main__':
    fail=D/'cascade'/'local'
    h=sha(fail/'index.json')
    require(h=='edf8e7f7a6c91fded61d6a7b1d60d88e00a0bc022d38a8757a6bcddcafa31f8f'and files(fail)==read(fail/'index.json')['files'],'failed predecessor')
    spec=dict(SPEC,failed=h,repair="Preserve seven-stream BF16 down projection layout as in gates. Require exact local output energies per block and final score identity. No change of criteria.",cuda=True,arms=ARMS,method="Exploratory after gates. At each name position only, build sparse incremental MLP product prediction relative to C, retaining top absolute predicted changes. No clean activation input. Recompute attention on the evolving estimated name state (full mask), propagate post-attention plus realized C MLP baseline and predicted native down write. active uses top C products instead, frozenQKV substitutes full-mask attention at current C state, noMLPcarry removes previously predicted MLP residual increments from feedback only. All outputs use only accumulated predicted MLP increments injected once on C at hs8, then B8..39. Local control must reproduce gates pred256. F evaluation only after each prediction. Full model weights and C required; no efficiency claim.",
    criteria="Compare G vs local, equal-budget active, and both feedback ablations independently. Require both panels' family bootstrap lower bounds above zero for each advantage. Report actual recovery, held-out limitations, same-color and four-prompt correct/back/lost, and 64-unit sensitivity. Not a new confirmation set.")
    gpu(protocol('rolling',spec,['rolling','cascade','gates'],['gates']),run)
