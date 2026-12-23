"""Post-hoc specificity of the clean gate rescue. Fixed E gate reference and per-row dose."""
from p4569_gpu import *
TAGS=['F','E','own','focus','wrongFocus','roll','alias','wrongAlias','opposite']
def patch(t,net,L,state,angle,ctx,mask,slots,ref):
    x=b.pad(t,state.flatten(1,2))
    def split(y):
        return y[:,:,:60].reshape(8,40,3,20,128).permute(0,2,3,1,4).contiguous().flatten(0,1).transpose(1,2)
    def merge(c,y):
        return t.cat([c[:,:,:18],split(y),c[:,:,38:]],2).transpose(1,2).contiguous().transpose(1,2)
    q,k,v=net.qkv(L,x,angle)
    y=b.masked_output(t,L,split(q),merge(ctx[0],k),merge(ctx[1],v),mask)
    post=x+L.self_attn.o_proj(b.pad(t,y.transpose(1,2).reshape(8,60,5120)))
    hidden=L.post_attention_layernorm(post)
    m=L.mlp
    g=m.act_fn(m.gate_proj(hidden))
    allg=g[:,:60].reshape(8,3,20,-1)
    if ref is None:
        own=allg[:,0].clone()
        off=allg[:,1].clone()
        allg[:,2].copy_(t.where(slots,own,allg[:,2]))
        extra=(own,off)
    else:
        allg.copy_(t.where(slots[:,None],ref,allg))
        extra=None
    return (post+m.down_proj(g*m.up_proj(hidden)))[:,:60].reshape_as(state).contiguous(),extra

def run(p,d):
    _,rows=b.inputs()
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=b.packed(t,net,old,rows)
        angle=tuple(t.nn.functional.pad(z[:,18:38].repeat(1,3,1),(0,0,0,4))for z in rot)
        blocks=[]
        for x,k,_ in batches:
            cut=b.maskset(t,k,m)[1]
            masks=[t.stack([z[:,:,18:38]for z in arm],1).flatten(0,1) for arm in [(m,cut,cut),(cut,cut,cut)]]
            tail=b.pad(t,x)[:,None,18:38].expand(-1,3,-1,-1)
            blocks.append([x,k,b.positions(t,k,38)[0][:,18:,None],masks,[tail]*3])
        del batches
        idx=np.arange(len(rows));other=b.kernel()['wrong'][idx//4]*4+idx%4
        donors=t.tensor(np.stack([idx^1,other^1,idx,idx^2,other^2,idx],1),device='cuda')
        lens=t.tensor([r['pos'][5]-18 for r in rows],device='cuda')
        dist=t.arange(20,device='cuda')[None,None,:]
        aligned=(dist*lens[donors][:,:,None]/lens[:,None,None].clamp_min(1)).round().long().clamp(0,19)
        need((aligned[:,:,0]==0).all().item(),'initial')
        doses=[]
        log('prepared',1,42)
        for l in range(40):
            with net.block(l)as L:
                if l<8:
                    clean=t.empty((len(rows),20,17408),device='cuda',dtype=t.bfloat16)
                    off=t.empty_like(clean)
                for loop in range(2 if l<8 else 1):
                    for j,r in enumerate(blocks):
                        s,k,slots,ms,branches=r
                        x=b.pad(t,s)
                        q,K,V=net.qkv(L,x,rot)
                        context=(K.repeat_interleave(3,0),V.repeat_interleave(3,0))
                        if l>=8 or loop==1:
                            y=b.finish(t,L,x,b.masked_output(t,L,q,K,V,m))
                            r[0]=y[:,:s.shape[1]].contiguous()
                        if l<8:
                            sl=slice(8*j,8*j+8)
                            if loop==0:
                                branches[0],teacher=patch(t,net,L,branches[0],angle,context,ms[0],slots,None)
                                clean[sl],off[sl]=teacher
                                continue
                            def norm(z):return z.flatten(2).norm(dim=-1)
                            dose=norm((clean[sl].float()-off[sl].float())[:,None]*slots[:,None])
                            seen=[dose]
                            for pack in (1,2):
                                sel=slice((pack-1)*3,pack*3)
                                indices=(donors[sl,sel,None],aligned[sl,sel])
                                v=(clean[indices].float()-off[indices].float())*slots[:,None]
                                if pack==1:v[:,2]=v[:,2].roll(113,-1)
                                else:v[:,2].neg_()
                                size=norm(v)
                                factor=dose/size.clamp_min(1.e-12)
                                val=(off[sl,None].float()+v*factor[...,None,None]).to(off.dtype)
                                actual=norm((val.float()-off[sl,None].float())*slots[:,None])
                                seen.append(actual)
                                branches[pack],_=patch(t,net,L,branches[pack],angle,context,ms[1],slots,val)
                            doses.append(t.cat(seen,1).cpu())
                        else:
                            for i in range(3):branches[i]=b.forward(t,net,L,branches[i],angle,[ms[0][::3].repeat_interleave(3,0)],context,None)
                        visible=t.arange(18,38,device='cuda')[None,:,None]<=k[:,7,None,None]
                        need(not ((branches[0][:,0]!=y[:,18:38])&visible).any().item(),'native')
                if l<8:del clean,off
                if l==7:
                    states=t.cat([t.cat([(v.float()*r[2][:,None]).sum(2) for v in r[4]],1).cpu()for r in blocks]).numpy()
                    need(np.allclose(states[:,:3],np.load(U/'clock2/local/arms.npy',mmap_mode='r')[:,[0,1,3]],atol=1e-5,rtol=1e-6),'hs8')
                    np.save(d/'arms.npy',states)
                log('B'+str(l),l+2,42)
        h=t.cat([t.cat([q[ii,:,r[1][:,7]-18]for q in r[4]],1)for r in blocks])
        del blocks,branches,r
        score=b.p56.score56(t,net,h,log)
        need(np.isfinite(score).all() and np.array_equal(score[:,:3],np.load(U/'clock2/local/score.npy')[:,[0,1,3]]),'score')
        np.savez(d/'field.npz',score=score,dose=t.cat(doses).reshape(8,len(rows),7).numpy(),donors=donors.cpu().numpy())
        log('saving',42,42)

if __name__=='__main__':
    plan=prepare(sys.argv[-1])
    check(U/'clock2/local/index.json','7db7a69baf5c01efc55e66e00c1b2a22d0422d2d4418f8f28853c6356fd908ac')
    plan['dependencies']['clock2']=sha(U/'clock2/local/index.json')
    plan['code']['p4569_gpu.py']=sha(Path(__file__).with_name('p4569_gpu.py'))
    plan['design']=dict(arms=TAGS,scope='Post-hoc after same-prompt gate rescue. Qwen3-14B 1336 original rows. No weights or center, 1h cap. No generalization claim.',
        method='B0..7 cut earlier-name attention. At all name positions clamp activated gate to E + aligned donor (F-E) normalized per layer/name to own span gate L2, keep live up. Align nearest relative positions anchored at first/last. Match same-name other focus or opposite name same focus against preexisting P4560 same-genus same-hue wrong donors for each. Roll 113 and reflect own. Eligibility all arms within 3 percent realized gate dose for all layers, all four queries per owner. No post-product match. Check exact clock2 scores and hs8 for F,E,own.',
        decision='Use all eligible same-genus same-hue matched owners. Test lower paired family bounds positive on BOTH name directions for normalized centered 11-color score error improvement vs E and vs matched wrong, also strict sensitivity. Report exact counts and hit at fixed gallery separately. Alias donor is the target species under the opposite name, target signal is supplied so not prediction. No identity inference on retrieval alone.')
    b.gpu.__globals__['D']=U
    b.gpu(plan,run)
