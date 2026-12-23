"""P4560 new diagnostic: split B0..3 and isolate key versus value on name-internal edges only."""
from p4560_base import *
ARMS='F cut0 cut1 cut2 cut3 peerK peerV peerKV focusK focusV focusKV doseK doseV'.split()
def run(p,d):
    a,rows,_=bank();mat=field('kernel')
    i,j=mat['u'],mat['v'];sizes=np.array([r['pos'][5] for r in rows]).reshape(-1,4)
    use=np.flatnonzero((sizes[i]==sizes[j]).all(1)&mat['good'][i]&mat['good'][j])
    require(len(use)==83,'eligible')
    take=(np.stack([i[use],j[use]],1)[:,:,None]*4+np.arange(4)).reshape(-1,8)
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=packed(t,net,old,[rows[h] for h in take.ravel()]);blocks=[]
        lo=18;hi=34
        for x,k,_ in batches:
            require(t.equal(k,k[ii^4])and t.equal(k,k[ii^1]),'position')
            cut=maskset(t,k,m)[1]
            blocks.append([[x]*len(ARMS),k,cut,(m&~cut)[:,:,lo:hi,:]])
        del batches
        log('prepared',1,41)
        energy=t.zeros((4,len(blocks),8,8),device='cuda')
        perhead=t.zeros((4,len(blocks),8,6,40),device='cuda')
        for l in range(40):
            with net.block(l)as layer:
                for b,(hs,idx,cut,link)in enumerate(blocks):
                    w=hs[0].shape[1]
                    def crop(x):return x[:,:w].contiguous()
                    if l>=4:
                        for k,h in enumerate(hs):hs[k]=crop(old.apply(layer,pad(t,h),m,rot))
                        continue
                    x=pad(t,hs[0]);q,K,V=net.qkv(layer,x,rot)
                    f=masked_output(t,layer,q,K,V,m)
                    hs[0]=crop(finish(t,layer,x,f))
                    for k in range(4):
                        hs[k+1]=crop(old.apply(layer,pad(t,hs[k+1]),cut if k==l else m,rot))
                    def delta(q,k,v,donor,mode):
                        v=v.float();Q=q[:,:,lo:hi].float()
                        dot=Q@k.float().transpose(2,3)*layer.self_attn.scaling
                        def weights(z):return z.masked_fill(~m[:,:,lo:hi],-t.inf).softmax(-1)
                        a=weights(dot)
                        if mode==1:return (a*link)@(V[donor].float()-v)
                        z=Q@K[donor].float().transpose(2,3)*layer.self_attn.scaling
                        y=weights(t.where(link,z,dot))
                        diff=(y-a)@v
                        if mode==2:diff=diff+(y*link)@(V[donor].float()-v)
                        return diff
                    def power(change):
                        return t.nn.functional.linear(change.transpose(1,2).reshape(8,16,5120),layer.self_attn.o_proj.weight.float()).norm(dim=-1)
                    def edit(x,out,change,j):
                        energy[l,b,:,j-5]=power(change).square().sum(1)
                        adj=out.clone()
                        adj[:,:,lo:hi]=(out[:,:,lo:hi].float()+change).bfloat16()
                        return crop(finish(t,layer,x,adj))
                    for h in range(6):
                        k=h+5;y=pad(t,hs[k]);qq,kk,vv=net.qkv(layer,y,rot)
                        out=masked_output(t,layer,qq,kk,vv,m)
                        dv=delta(qq,kk,vv,ii^(4 if h<3 else 1),h%3)
                        perhead[l,b,:,h]=dv.square().sum((-2,-1))
                        hs[k]=edit(y,out,dv,k)
                    # Equal-amplitude secondary test uses fixed F local displacements.
                    mov=[delta(q,K,V,ii^4,h)for h in (0,1)]
                    target=t.minimum(power(mov[0]),power(mov[1]))
                    for h,v in enumerate(mov):
                        k=11+h;y=pad(t,hs[k])
                        out=masked_output(t,layer,*net.qkv(layer,y,rot),m)
                        hs[k]=edit(y,out,v*(target/power(v).clamp_min(1.e-18))[:,None,:,None],k)
                log('B'+str(l),l+1,41)
        h=t.cat([t.stack([x[ii,r[1][:,-1]]for x in r[0]],1)for r in blocks])
        scores=p56.score56(t,net,h,log).reshape(len(use),2,2,2,len(ARMS),15)
        vals=dict(use=use,take=take,score=scores,energy=energy.cpu().numpy(),head=perhead.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**vals)
        require(np.array_equal(scores[...,0,:].reshape(-1,15),baseline()[take.ravel(),0]),'F')
        e=vals['energy']
        require(np.allclose(e[...,6],e[...,7],rtol=1.e-5,atol=1.e-6)and np.max(e[0,...,3:6])==0,'dose or causality')
        require(all(np.isfinite(v).all()for v in vals.values()),'finite')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=ARMS,budgetMiB=128,
        scope='After early. 83 P4559 within-genus same-reference-hue pairs, both names separately equal lengths, F all eight correct. Primary diagnostics, not blind. Same nested sampling and frame. Both directions. 3600 s. Primary effect localized to B0..3 for scores only.',
        method='Block internal earlier-name edges one block at a time. Independent B0..3 swap of K, V, or both to opposite species or other focus at same earlier name positions only (donor native F, current query). All non-name logits kept but softmax denominator recomputed. At B0 same-name alternate focus must give exactly zero on K/V. Separate additive doseK/V use F-local changes scaled to smaller post-O norm per position. Report per-head pre-O energy without head causal claims.',
        decision='Require bit exact natural replay. Compare individual block damage to D vs F with baseline E, same for H, both forms. Swap projection B = <D-Dtest,D>/(2||D||²) or use within-name frame difference for focus, .5 possible collapse, 1 complete swap only with small residual. Compare error to donor not just shift; require advantage vs competitor on both forms with positive family lower bound, matched second test for peer K vs V. Separate early contextual effect from actual retrieval and identity loss.')
    gpu(protocol('edge',spec,['edge'],['measure','kernel']),run)
