"""Cross the direction of attention and MLP intervention on name tokens alone, B8-19."""
from p4559_base import *
ARMS='C R C_A C_M C_AM R_A R_M R_AM'.split()
def intervention(t,net,layer,x,m,rot,name,swap):
    q,k,v=net.qkv(layer,x,rot)
    p=x+project(masked_output(t,layer,q,k,v,m),layer)
    if swap is not None and swap[0] is not None:
        p=t.where(name,(x.float()+swap[0]).bfloat16(),p)
    y=p+layer.mlp(layer.post_attention_layernorm(p))
    if swap is not None and swap[1] is not None:
        y=t.where(name,(p.float()+swap[1]).bfloat16(),y)
    return y,(p.float()-x.float(),y.float()-p.float())
def run(p,d):
    t,old,log=entry(d);mat=doc()
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        blocks,m,rot=init58(t,net,old,frames(),ii)
        out={};size=t.zeros((12,len(blocks),8,4),device='cuda')
        def snap(l):
            # Preserve native C,R only, including the exact prefix needed for later replay.
            if l in [8,20]:
                w=max(r[0][0].shape[1] for r in blocks)
                z=t.cat([t.stack([pad(t,x)[:,:w]for x in r[0][:2]],1)for r in blocks])
                np.save(d/('state'+str(l)+'.npy'),freeze(t,z));del z
            if l in [8,10,12,14,16,18,20,24,28,32,36]:
                v=gram(t,blocks,len(blocks[0][0]),mat)
                out['edges']=v['edges'];out['g'+str(l)]=v['gram']
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,r in enumerate(blocks):
                    if l<8:
                        early(t,net,old,layer,r,rot,m,ii,l)
                        if l==7:r[0].pop(1)
                        continue
                    states,name,k=r[:3];w=name.shape[1]
                    if l>=20:
                        r[0]=[old.apply(layer,pad(t,x),m,rot)[:,:w].contiguous()for x in states]
                        continue
                    if l==8:states.extend([states[0]]*3+[states[1]]*3)
                    where=t.nn.functional.pad(name,(0,64-w))[:,:,None]
                    def f(i,swap=None):return intervention(t,net,layer,pad(t,states[i]),m,rot,where,swap)
                    c,a=f(0);u,b=f(1);z=[c,u]
                    if j==0:
                        for i in range(2):require(t.equal(z[i],old.apply(layer,pad(t,states[i]),m,rot)),'native')
                    for h in range(2,8):
                        A,M=b if h<5 else a
                        mode=(h-2)%3
                        z.append(f(h,(A if mode!=1 else None,M if mode!=0 else None))[0])
                    def norm(x):return (x.square()*where).sum((1,2))
                    ad=b[0]-a[0];md=b[1]-a[1]
                    size[l-8,j]=t.stack([norm(ad),norm(md),norm(ad+md),norm(u.float()-c.float())],-1)
                    r[0]=[x[:,:w].contiguous() for x in z]
                snap(l+1)
                log('B'+str(l),l+1,41)
        s=nextscore(t,blocks,net,log)
        out.update(score=s,size=size.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**out)
        ref=p58.field('joint')
        require(np.array_equal(s[...,:2,:],ref['score'][...,[1,9],:]),'baseline')
        for l in [8,12,16,20,28,36]:
            require(np.allclose(out['g'+str(l)][:2],ref['gram'+str(l)][[0,2]],atol=2.e-5,rtol=0),'gram')
        require(all(np.isfinite(v).all()for v in out.values()),'finite')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=ARMS,budgetMiB=2304,
      method="P4558 focus F available; C early block, R hs8 rolling. Cross B8-19 at name positions only. Replace post-residual minus input increment A or M or both by opposite native trajectory, computing unclamped modules on evolving state; prefix/suffix unchanged mechanisms. BF16 after additions. C_A means start C force R attention increments; R_A starts R force C attention increments. C,R native endpoints exact replay. Preserve BF16 C,R hs8/20, name geometry and energy throughout.",
      criteria="Centered species difference in 11 hues. G=1-SSE to opposite/SSE C-R. Report directions separately, positive paired family lower for A vs M or reverse both historical panels, sensitivity same color and both forms. Compare G with vs without both increments in each direction, and alignment. No inference of necessity from unbalanced displacement. If residual carry dominates, test by direct 20-state isolation later. Report truth, shared vs individual separately.")
    gpu(protocol('middle',spec,['middle']),run)
