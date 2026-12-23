"""Matched name write magnitudes, exploratory replication after seeing unequal interventions."""
from p4557_focus import *
def equalize(t,h,W):
    # Match each query and each block separately after linear O in FP32. Interpolate only, no amplification.
    def project32(x):return t.nn.functional.linear(x.transpose(2,3).reshape(8,8,7,-1),W)
    def norms(x):return x.square().sum(-1)
    a=h[:,:1]
    size=norms(project32(h-a))
    pairs=size[:,2:].reshape(8,3,2,7)
    f=(pairs.amin(2,keepdim=True)/pairs.clamp_min(1.e-25)).sqrt().reshape(8,6,7)
    targets=t.cat([h[:,:2],a+(h[:,2:]-a)*f[:,:,None,:,None]],1)
    # Secondary measure of rounding the name contribution alone, not the whole flowing trajectory.
    quant=project32(targets.bfloat16().float()-a.bfloat16().float())
    return targets,size.sum(-1),norms(project32(targets-a)).sum(-1),norms(quant).sum(-1),norms((targets-a).transpose(2,3).reshape(8,8,7,-1)).sum(-1)
def run(p,d):
    t,old,log=entry(d)
    rows=read(SRC56/'frames/local/frame.json')['rows']
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        init,m,rot=packed(t,net,old,rows);blocks=[]
        for x,k,_ in init:
            src=source(t,k);angle=packpos(t,rot,src[0],ii)
            require(t.equal(k,k[ii^2]),'same positions')
            blocks.append([x,src,angle,None])
        del init
        active=(ii>0)[None,:,None,None,None]
        replay=t.zeros((40,len(blocks)),device='cuda',dtype=t.int32)
        dev=t.zeros((16,len(blocks),8,8),device='cuda')
        matched=t.zeros_like(dev);quant=t.zeros_like(dev);unc=t.zeros_like(dev)
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                W=layer.self_attn.o_proj.weight.float()if 20<=l<36 else None
                for j,row in enumerate(blocks):
                    small,src,angle,state=row
                    x=pad(t,small);target=None
                    if 20<=l<36:
                        y,K,V,values,_,_,_=compute(t,layer,net,x,m,rot,src,ii)
                        values,dev[l-20,j],matched[l-20,j],quant[l-20,j],unc[l-20,j]=equalize(t,values,W)
                        target=(values,active)
                        if j==0:require(t.equal(y,old.apply(layer,x,m,rot)),'native')
                    else:
                        y=old.apply(layer,x,m,rot)
                        if l>=36:_,K,V=net.qkv(layer,x,rot)
                    if l>=20:
                        if state is None:state=x[ii[:,None],src[0]][:,None].expand(-1,8,-1,-1)
                        row[3]=propagate(t,net,layer,state,(K,V),angle,src,ii,target)
                        replay[l,j]=(row[3][:,0]!=y[ii[:,None],src[0]]).sum()
                    row[0]=y[:,:small.shape[1]].contiguous()
                log('B'+str(l),l+1,41)
                require(not replay[l].any().item(),'native pack')
        E=t.cat([b[3][:,:,-1]for b in blocks])
        score=p56.score56(t,net,E,log).reshape(-1,2,2,8,15)
        values=dict(score=score,dose=dev.cpu().numpy(),matched=matched.cpu().numpy(),quant=quant.cpu().numpy(),unc=unc.cpu().numpy(),replay=replay.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**values)
        ref=p56.field('focus')['score']
        require(np.array_equal(score[...,0,:],ref[...,0,:])and np.array_equal(score[...,1,:],ref[...,2,:]),'old and A replay')
        require(np.allclose(values['matched'][...,2::2],values['matched'][...,3::2],rtol=2.e-5,atol=1.e-7),'pairwise dose')
        require(all(np.isfinite(v).all()for v in values.values()),'finite')

if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=ARM,method="P4557 focus found Q larger than K. Replicate with equal intended name-write norm after attention output weight, FP32 per layer and suffix query (Q vs K, nameK vs otherK, mass vs conditional separately). Scale toward F only to smaller displacement; F and A unchanged, recipient V, no other-frame colors. Check quantization on isolated targets. Not a claim of matched subsequent hidden states or equal path effect.",
        decision="Paired G to A and opposite-frame natural outputs vs F, both panels and forms, including prior clean sensitivity. Q direction preference requires both A and full Q-minus-K positive lower family bound in each panel and form. Check projected dose equality. Report conflict and nulls.")
    gpu(protocol('qdose',spec,['qdose','focus'],['focus']),run)
