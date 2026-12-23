"""P4559. Keep recipient C QK weights and compare three alternate-name value estimators."""
from p4559_base import *
ARMS=['native','exact','uniform','uniformWrong','slot','slotWrong','key','keyWrong']
def build(t,ii,A,K,V,keep,u,exact,W):
    # A: receiver C attention on up to ten name pieces. K: its pre-RoPE normalized key.
    def candidate(flip):
        donor=ii^flip
        has=keep[donor];n=has.sum(-1)
        dv=V[donor]
        mean=dv.sum(2,keepdim=True)/n[:,None,None,None]
        avg=A.sum(-1,keepdim=True)*mean
        p=t.arange(10,device='cuda')
        k=keep.sum(-1)
        # Nearest normalized midpoint in donor, one anchor per recipient piece.
        idx=(((p[None]+.5)*n[:,None]/k[:,None]).long()).minimum(n[:,None]-1)
        slot=A@dv.gather(2,idx[:,None,:,None].expand(-1,40,-1,128))
        sim=(K@K[donor].transpose(2,3))*128**.5
        align=sim.masked_fill(~has[:,None,None,:],-t.inf).softmax(-1)
        keyed=(A@align)@dv
        return [avg,slot,keyed]
    own=candidate(1);other=candidate(5)
    h=t.stack([s for item in zip(own,other)for s in item],1)
    def proj(x):return t.nn.functional.linear(x.transpose(2,3).reshape(8,-1,7,5120),W)
    pm=proj(h);size=pm.norm(dim=-1);goal=size.amin(1,keepdim=True)
    scaled=h*(goal/size.clamp_min(1.e-18))[:,:,None,:,None]
    yes=proj(scaled)
    target=proj((exact-u)[:,None])
    def ss(x):return x.square().sum((-1,-2))
    rec=t.stack([ss(yes),ss(yes-target),ss(target).expand(-1,6),ss(pm)],-1)
    err=(yes.norm(dim=-1)-goal).abs().amax()
    return t.cat([u[:,None],exact[:,None],u[:,None]+scaled],1),rec,err
def run(p,d):
    pairs=pairs59();rows=frames();ids=np.array([e['ids']for e in pairs])
    take=(ids[:,:,None]*4+np.arange(4)).reshape(-1,8)
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        parts,m,rot=packed(t,net,old,rows)
        blocks=[];stream=[]
        states=np.load(D/'middle/local/state20.npy',mmap_mode='r')
        for j,(x,k,_)in enumerate(parts):
            loc=k[:,4:5]+t.arange(10,device='cuda')
            blocks.append([list(thaw(t,np.array(states[j*8:j*8+8])).unbind(1)),source(t,k),loc,loc<=k[:,5:6]])
        del states,parts
        for q in take:
            k=t.tensor([rows[h]['pos']for h in q],device='cuda')
            require(t.equal(k,k[ii^4]),'length')
            src=source(t,k)
            stream.append([t.tensor(q,device='cuda'),src,packpos(t,rot,src[0],ii),None])
        n=len(rows);tail=t.empty((2,n,7,5120),dtype=t.bfloat16,device='cuda')
        buffer=t.empty((2,n,40,64,128),dtype=t.bfloat16,device='cuda')
        U=t.empty((2,n,40,7,128),device='cuda')
        dv=t.empty((n,40,10,128),device='cuda');key=t.empty_like(dv)
        att=t.empty((n,40,7,10),device='cuda')
        keep=t.cat([r[3]for r in blocks])
        record=t.empty((16,len(stream),8,6,4),device='cuda')
        replay=t.zeros((20,len(stream)),device='cuda',dtype=t.int32);errors=t.zeros_like(replay,dtype=t.float32)
        active=(ii>0)[None,:,None,None,None]
        log('prepared',1,21)
        for l in range(20,40):
            with net.block(l)as layer:
                for j,(h,src,loc,valid)in enumerate(blocks):
                    ix=slice(j*8,j*8+8)
                    x=pad(t,h[0]);w=h[0].shape[1]
                    c,k,v,a,u,_=readname(t,layer,net,x,m,rot,src,ii)
                    y,_,rv,_,_,_=readname(t,layer,net,pad(t,h[1]),m,rot,src,ii)
                    buffer[0,ix]=k;buffer[1,ix]=v
                    if l==20:tail[0,ix]=x[ii[:,None],src[0]]
                    tail[1,ix]=c[ii[:,None],src[0]]
                    if l<36:
                        U[0,ix]=u;U[1,ix]=a@rv.float()
                        att[ix]=a.gather(-1,loc[:,None,None,:].expand(-1,40,7,-1))*valid[:,None,None,:]
                        delta=(rv.float()-v.float()).transpose(1,2)[ii[:,None],loc].transpose(1,2)
                        dv[ix]=delta*valid[:,None,:,None]
                        module=layer.self_attn
                        k0=module.k_norm(module.k_proj(layer.input_layernorm(x)).view(8,64,-1,128))
                        k1=k0[ii[:,None],loc].transpose(1,2).repeat_interleave(net.G,1)
                        key[ix]=t.nn.functional.normalize(k1.float(),dim=-1)
                    h[0]=c[:,:w].contiguous();h[1]=y[:,:w].contiguous()
                W=layer.self_attn.o_proj.weight.float()
                for j,r in enumerate(stream):
                    ix,src,angle,state=r
                    if state is None:state=tail[0,ix][:,None].expand(-1,8,-1,-1)
                    target=None
                    if l<36:
                        vals,record[l-20,j],errors[l-20,j]=build(t,ii,att[ix],key[ix],dv[ix],keep[ix],U[0,ix],U[1,ix],W)
                        target=vals,active
                    r[3]=propagate(t,net,layer,state,(buffer[0,ix],buffer[1,ix]),angle,src,ii,target)
                    replay[l-20,j]=(r[3][:,0]!=tail[1,ix]).sum()
                log('B'+str(l),l-19,21);require(not replay[l-20].any().item(),'suffix')
        z=t.cat([r[3][:,:,-1] for r in stream])
        s=p56.score56(t,net,z,log).reshape(-1,2,2,2,8,15)
        log('saving',21,21)
        values=dict(score=s,take=take,dose=record.cpu().numpy(),maxerr=errors.cpu().numpy(),replay=replay.cpu().numpy())
        np.savez(d/'field.npz',**values)
        ref=p58.field('joint')['score'][ids]
        require(np.array_equal(s[...,:2,:],ref[...,[1,7],:]),'C and exact V')
        require(all(np.isfinite(v).all()for v in values.values())and values['maxerr'].max()<2.e-4,'dose')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=ARMS,budgetMiB=256,method="Restart exact P4559 C and R at hs20. Recipient C attention on name held before updating suffix. Exact control A_C V_R. Alternate-name R-C value per donor token, never receiving R for prediction. Transfer by uniform mean, nearest fractional position, or row-softmax of pre-RoPE C key cos*sqrt(128) per head. 396 paired same vs wrong owners. All six estimated deltas matched to minimum post-O norm per suffix per layer. Factual labels never in predictor. Same prefix; opposite name mandatory. A_C from C baseline, no new natural prompt.",
        test="Primary within same gold: centered pair contrast squared error recovery to exact V, then to R. Require G positive, own over wrong, and key over slot and uniform, both forms and both panels with lower family bounds. Report pooled shared and absolute separately. Require native and exact V bit replay against P4558. No claim of natural binding or editing from an external value estimator.")
    gpu(protocol('values',spec,['values'],['middle']),run)
