"""A boundary edge bracketed by its two immediate within-word neighbors. No suffix effect in this stage."""
from p4557_base import *
ARMS=['F']+[u+'_'+v for u in ['cut','mass','size']for v in ['left','boundary','right']]
def link(d):
    g=labels(d);a=[]
    for x in g:
        j=[i for i in range(2,63)if x[i-2]>0 and x[i-2]==x[i-1]and x[i]>x[i-1]and x[i+1]==x[i]]
        a.append(j[0]if j else -1)
    a=np.array(a)
    require(np.array_equal(g,p56.field('replay')['word']),'word check')
    eligible=(a.reshape(-1,4)>0).all(1);pair=eligible[np.array([r['ids']for r in d['pairs']])].all(1)
    require([eligible.sum(),pair[:289].sum(),pair[289:].sum()]==[207,161,34],'cohort')
    return a
def setup(t,m,a,ii):
    pos=a[:,None]+t.tensor([-1,0,1],device='cuda')
    pos=pos.clamp_min(1)
    q=t.arange(64,device='cuda')
    result=[]
    for j in range(3):
        i=pos[:,j];keep=m.clone()
        keep[ii,0,i,i-1]=a<0
        result.append((i,keep,q[None,:]<=i[:,None]))
    return result
def diff(t,x,layer,net,rot,m,edge,ii,valid):
    query,blocked,visible=edge
    q,k,v=net.qkv(layer,x,rot)
    Q=q[ii,:,query].float().unsqueeze(-2)
    logits=(Q@k.float().transpose(2,3)).squeeze(-2)*layer.self_attn.scaling
    al=logits.masked_fill(~visible[:,None,:],-t.inf).softmax(-1)[ii,:,query-1]*valid[:,None]
    out=masked_output(t,layer,q,k,v,m)
    alt=masked_output(t,layer,q,k,v,blocked)
    p0=x+project(out,layer)
    p1=x+project(alt,layer)
    delta=p1[ii,query].float()-p0[ii,query].float()
    return p0,p1,al,delta,out,alt
def execute(p,d):
    mat=doc();a=link(mat);t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        blocks,m,rot=makeblocks(t,net,old,mat)
        for r,part in zip(blocks,t.tensor(a,device='cuda').split(8)):r.extend([setup(t,m,part,ii),part>0])
        log('prepared',1,17)
        records=t.zeros((8,len(blocks),3,3,8,5),device='cuda')
        for l in range(16):
            with net.block(l)as layer:
                for j,r in enumerate(blocks):
                    states,name,k,ed,valid=r;w=name.shape[1]
                    if l>=8:
                        r[0]=[old.apply(layer,pad(t,x),m,rot)[:,:w].contiguous()for x in states]
                        continue
                    natural=old.apply(layer,pad(t,states[0]),m,rot)
                    new=[natural[:,:w].contiguous()]
                    for mode in range(3):
                        branch=[diff(t,pad(t,states[0 if not l else 1+mode*3+s]),layer,net,rot,m,e,ii,valid)for s,e in enumerate(ed)]
                        alpha=t.stack([v[2]for v in branch]);size=t.stack([v[3].norm(dim=-1)for v in branch])
                        amin=alpha.amin(0);smin=size.amin(0)
                        for s,(p0,p1,al,delta,u,v)in enumerate(branch):
                            query=ed[s][0]
                            if mode==0:
                                post=p1;mass=al;goal=size[s]
                            elif mode==1:
                                # Moving a fraction beta towards renormalized deletion removes beta*alpha.
                                beta=amin/al.clamp_min(1.e-25)
                                out=u.clone()
                                out[ii,:,query]=(u[ii,:,query].float()+beta[...,None]*(v[ii,:,query].float()-u[ii,:,query].float())).bfloat16()
                                post=pad(t,states[0 if not l else 1+mode*3+s])+project(out,layer)
                                mass=beta*al;goal=size[s]
                            else:
                                beta=smin/size[s].clamp_min(1.e-25)
                                post=p0.clone();post[ii,query]=(p0[ii,query].float()+beta[:,None]*delta).bfloat16()
                                mass=al*beta[:,None];goal=smin
                            exert=(post[ii,query].float()-p0[ii,query].float()).norm(dim=-1)
                            records[l,j,mode,s]=t.stack([al.sum(1),mass.sum(1),size[s],goal,exert],1)
                            new.append(finish56(t,layer,post)[:,:w].contiguous())
                    r[0]=new
                log('B'+str(l),l+1,17)
        res=gram(t,blocks,len(ARMS),mat)
        res.update(boundary=a,checks=records.cpu().numpy())
        log('saving',17,17);np.savez(d/'field.npz',**res)
        verify_geo(res,[(0,0)])
        require(all(np.isfinite(v).all()for v in res.values()),'finite')
        metrics=res['checks'];require(np.max(np.ptp(metrics[:,:,1,:,:,1],axis=2))<1.e-4,'mass')
        require(np.max(np.ptp(metrics[:,:,2,:,:,3],axis=2))==0,'norm')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=ARMS,scope2="First whitespace boundary with each adjacent word >=2 tokens. One immediate preceding attention link at query b-1,b,b+1 across B0-7. Center crosses a space. Flanks are prior word end and next word second piece. Same distance, bracket position but different query identities. Ineligible names unaltered. Primary both names for A/B eligible, 161+34 pairs. Compare native cut; separately headwise minimum intended removed probability among three evolving branches per prompt per layer; separately minimum residual displacement before MLP. BF16 rounding assessed. No-lookup of colors for interventions. Require greater loss on average flanks with positive CI for boundary-minus-flanks on both panels and both controls; report side asymmetry and comparisons to unmodified F. Use hs16 matching only; no hue endpoint from this stage.")
    gpu(protocol('border',spec,['border'],[]),execute)
