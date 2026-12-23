"""B20..35 joint name rescue and learned mappings in native suffix propagation."""
from p4560_kernel import *
JOINT='E exact self alias wrong joint jointWrong jointCross'.split()
LEARN=['E',*MAP,'write','writeWrong']
def mapped(t,z,fold,coef,other):
    # z[plant,form x frame, 7*5120], pre-O head contributions, never target logits
    v=z.view(334,4,-1).transpose(0,1).contiguous()
    x=t.nn.functional.normalize(v,dim=-1)
    K=(x@x.transpose(-1,-2)).cpu().numpy().astype(float)
    fit=t.tensor(np.stack([ridge(K[j^2],fold)for j in range(4)]),device='cuda',dtype=t.float32)
    out=t.cat((coef,fit[None]))
    y=out@v
    h=y.transpose(1,2).reshape(6,len(z),40,7,128)
    return h,fit
def joint(t,z,W,i,other):
    # First align energy after W_O. For mixtures normalize each component before adding.
    def norm(v):
        return t.nn.functional.linear(v.transpose(1,2).reshape(8,7,5120),W).norm(dim=-1)[:,None,:,None]
    def unit(v):return v/norm(v).clamp_min(1.e-18)
    a,b,c,d=[z[k]for k in [i,i^2,other[i]^2,i^3]]
    scale=t.stack([norm(v)for v in [a,b,c,d]]).amin(0)
    x,y,u,h=[unit(v)for v in [a,b,c,d]]
    moves=[r*scale for r in [x,y,u,unit(x+y),unit(x+u),unit(x+h)]]
    dose=t.stack([norm(v).reshape(8,7)for v in moves],-1)
    return t.stack([a*0,a,*moves],1),dose
def run(p,d):
    a,rows,ix=bank();data=field('kernel');n=len(rows)
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        other=t.tensor((data['wrong'][:,None]*4+np.arange(4)).ravel(),device='cuda')
        fold=data['fold'];coef=t.tensor(data['w'],device='cuda')
        states=np.load(D/'early/local/state20.npy',mmap_mode='r')
        batches,m,rot=packed(t,net,old,rows);blocks=[]
        for j,(x,k,_)in enumerate(batches):
            src=source(t,k);angle=packpos(t,rot,src[0],ii)
            h=thaw(t,np.array(states[j*8:j*8+8]))
            w=x.shape[1];e=h[:,1]
            tail=e[ii[:,None],src[0]][:,None].expand(-1,8,-1,-1)
            blocks.append([[h[:,0,:w],e[:,:w]],k,src,angle,[tail,tail]])
        del batches,states
        z=t.empty((n,40,7,128),device='cuda')
        u=t.empty_like(z)
        buffer=t.empty((2,n,40,64,128),dtype=t.bfloat16,device='cuda')
        active=(ii>0)[None,:,None,None,None]
        replay=t.zeros((20,len(blocks),2),device='cuda',dtype=t.int32)
        errors=t.zeros((16,n,14,3),device='cuda')
        dose=t.zeros((16,n,7,6),device='cuda')
        weights=[];log('prepared',1,21)
        for l in range(20,40):
            with net.block(l)as layer:
                for j,r in enumerate(blocks):
                    h,k,src=r[:3];w=h[0].shape[1];sl=slice(j*8,j*8+8)
                    f,_,_,_,uf,_=readname(t,layer,net,pad(t,h[0]),m,rot,src,ii)
                    e,K,V,_,ue,_=readname(t,layer,net,pad(t,h[1]),m,rot,src,ii)
                    r[0]=[f[:,:w].contiguous(),e[:,:w].contiguous()]
                    buffer[0,sl]=K;buffer[1,sl]=V;u[sl]=ue;z[sl]=uf-ue
                if l<36:
                    y,fit=mapped(t,z,fold,coef,other);weights.append(fit.cpu().numpy())
                    W=layer.self_attn.o_proj.weight.float()
                for j,(h,k,src,angle,stream)in enumerate(blocks):
                    sl=slice(j*8,j*8+8);pos=ii+j*8
                    if l<36:
                        first,dose[l-20,sl]=joint(t,z,W,pos,other)
                        second=t.cat([first[:,:1],y[:,sl].transpose(0,1),y[-1,other[pos]][:,None]],1)
                        # Keep native output projection error, relative to true unscaled write.
                        moves=t.cat([first[:,1:],second[:,1:]],1)
                        pm=t.nn.functional.linear(moves.transpose(2,3).reshape(8,14,7,5120),W)
                        def ss(v):return v.square().sum((-1,-2))
                        errors[l-20,sl]=t.stack([ss(pm),ss(pm-pm[:,:1]),ss(pm[:,:1]).expand(-1,14)],-1)
                    for b in range(2):
                        target=(u[sl,None]+(first if b==0 else second),active)if l<36 else None
                        stream[b]=propagate(t,net,layer,stream[b],(buffer[0,sl],buffer[1,sl]),angle,src,ii,target)
                        replay[l-20,j,b]=(stream[b][:,0]!=h[1][ii[:,None],src[0]]).sum()
                if l<36:del y
                log('B'+str(l),l-19,21)
                require(not replay[l-20].any().item(),'suffix replay')
        del buffer,u,z
        scores=t.cat([t.cat([y[:,:,-1]for y in r[4]],1)for r in blocks])
        ref=t.cat([t.stack([x[ii,r[1][:,-1]]for x in r[0]],1)for r in blocks])
        s=p56.score56(t,net,scores,log);v=p56.score56(t,net,ref,log)
        out=dict(score=s,reference=v,weights=np.stack(weights),replay=replay.cpu().numpy(),errors=errors.cpu().numpy(),dose=dose.cpu().numpy())
        log('saving',21,21);np.savez(d/'field.npz',**out)
        require(np.array_equal(v,baseline())and np.array_equal(s[:,[0,8]],v[:,[1,1]]),'native')
        require(all(np.isfinite(x).all()for x in out.values()),'finite')
        md=out['dose'];require(np.allclose(md,md[...,:1],atol=4.e-6,rtol=1.e-5),'balance')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=JOINT+LEARN,budgetMiB=256,
        method='Restart F/E hs20. At each B20..35 and 7 suffix slots, block current name write and restore E write + estimated F-E. Compare unscaled exact, self, alias, other same-hue congener, joint self+alias versus self+wrong, other focus for second name. Last six unit vectors or renormalized sums with same post-output-projection norm per layer slot and recipient, downmatched to smallest of four donors. No mix credit without true-over-wrong, self and disambiguating contrast.',
        mapping='Second 8-arm suffix replay. Family-cross-fitted kernel stage weights times training F-E writes in native attention heads. Also fit KRR each layer using flattened 7-slot opposite-name delta itself, with matched wrong donor. No test answer, no own delta in prediction for alias or write. No oracle dose for learned maps. Inputs include source response and held-out receiver E anchor. Not an embedding-only or generative identity test.',
        decision='Use same-color pair G to F relative E, both perfect then all, strict sensitivity, forms and prefix contrast. Require positive lower CI plus joint over matched self and jointWrong. Require learned write over prior and writeWrong, both forms, same criteria. Post-O reconstruction error and correctness versus G separate. Wrong donors restricted to 334 panel. Counterfactual teacher supplies own signal, externally picked controls.')
    gpu(protocol('late',spec,['kernel','late'],['early','kernel']),run)
