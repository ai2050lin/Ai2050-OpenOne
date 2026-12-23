"""Eight matched intervention streams. Only suffix states can change. Verify against full forward."""
from p4555_base import *
from p4555_survey import source,parts
def natural(t,net,layer,x,mask,rot,src,ii):
    loc,allow,c=src
    q,k,v=net.qkv(layer,x,rot)
    o=masked_output(t,layer,q,k,v,mask)
    query=q.transpose(1,2)[ii[:,None],loc].transpose(1,2).float()
    weight=((query@k.float().transpose(2,3))*layer.self_attn.scaling).masked_fill(~allow,-t.inf).softmax(-1)*c
    return finish(t,layer,x,o),k,v,weight@v.float(),weight.sum(-1,keepdim=True)
def packpos(t,angles,loc,ii):
    return tuple(t.nn.functional.pad(a[ii[:,None],loc].repeat(1,8,1),(0,0,0,8))for a in angles)
def propagate(t,net,layer,s,ctx,angle,src,ii,target):
    # s[row,arm,suffix,d], prefix identical across arms. Pack only position-wise ops; restore SDPA rows.
    loc,allow,c=src
    x=pad(t,s.reshape(8,56,5120))
    q,ks,vs=net.qkv(layer,x,angle)
    def slots(h):return h[:,:,:56].reshape(8,40,8,7,128).transpose(1,2)
    def update(old,new):
        kv=old.transpose(1,2)[:,None].expand(-1,8,-1,-1,-1).contiguous()
        kv[ii[:,None,None],ii[None,:,None],loc[:,None,:]]=slots(new).transpose(2,3)
        return kv.flatten(0,1).transpose(1,2)
    K=update(ctx[0],ks);V=update(ctx[1],vs)
    Q=slots(q).transpose(2,3).contiguous().transpose(2,3).flatten(0,1)
    legal=allow.repeat_interleave(8,0)
    out=masked_output(t,layer,Q,K,V,legal)
    if target is not None:
        weights=((Q.float()@K.float().transpose(2,3))*layer.self_attn.scaling).masked_fill(~legal,-t.inf).softmax(-1)
        u=(weights*c.repeat_interleave(8,0))@V.float()
        t0,change=target
        delta=t.where(change,t0-u.reshape(8,8,40,7,128),0.)
        out=(out.float()+delta.flatten(0,1)).bfloat16()
    o=out.transpose(1,2).reshape(8,56,5120)
    h=x+layer.self_attn.o_proj(pad(t,o))
    y=h+layer.mlp(layer.post_attention_layernorm(h))
    return y[:,:56].reshape(8,8,7,5120).contiguous()
def aligned(t,s,amp):
    size=s.square().sum((1,2,3),keepdim=True)
    return s*(amp/size.clamp_min(1e-20)).sqrt()
def targets(t,u,w,ii,mode,flags=None):
    # Center is shared within form. Reverse uses the identical donor contrast with opposite sign.
    M=(u+u[ii^1])*.5;dev=u-M
    power=dev.square().sum((1,2,3),keepdim=True)
    sign=(1-2*(ii%2))[:,None,None,None]
    def pair(y):
        z=aligned(t,y[ii^2],power)
        return M+z,M-z
    if mode=='components':
        val,mass=parts(t,u,w)
        values=[u,M,*pair(dev),*pair(val[ii//2]*sign),*pair(mass[ii//2]*sign)]
        cond=t.tensor([False]+[True]*7,device='cuda')[None,:,None,None,None]
    elif mode=='heads':
        values=[u];masks=[t.zeros_like(flags[0])]
        for f in flags:
            d=dev*f;repl=aligned(t,d[ii^2],d.square().sum((1,2,3),keepdim=True))
            values.extend([M,M+repl,M-repl]);masks.extend([f]*3)
        # Sham: replace the mass-balanced selected set by its own natural write.
        values.append(u);masks.append(flags[0])
        cond=t.stack(masks,1)
    else:
        raise ValueError(mode)
    result=t.stack(values,1)
    norms=((result-M[:,None])*cond).square().sum((2,3,4))
    return (result,cond),norms
def collect(p,d,mode):
    t,old,log=entry(d);rec=panel()
    start=rec['idx'][0];rows=rec['rows'][start*16:]
    heads=read(D/'freeze/local/heads.json')
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        init,mask,rot=packed(t,net,old,rows)
        chunks=[]
        for x,k,_ in init:
            src=source(t,k)
            chunks.append([x,src,packpos(t,rot,src[0],ii),None])
        del init
        dose=t.zeros((40,len(chunks),8,8),device='cuda')
        log('prepared',1,41)
        replay=t.zeros((40,len(chunks)),device='cuda',dtype=t.int32)
        for l in range(40):
            with net.block(l)as layer:
                flags=[t.isin(t.arange(40,device='cuda'),t.tensor(heads[l][k],device='cuda'))[None,:,None,None]for k in ['H','J']]
                for j,row in enumerate(chunks):
                    small,src,angle,state=row
                    x=pad(t,small);loc=src[0]
                    y,k,v,u,w=natural(t,net,layer,x,mask,rot,src,ii)
                    if j==0:require(t.equal(y,old.apply(layer,x,mask,rot)),'full replay')
                    if l>=12:
                        if state is None:state=x[ii[:,None],loc][:,None].expand(-1,8,-1,-1)
                        target=None
                        if l<36:
                            target,dose[l,j]=targets(t,u,w,ii,mode,flags)
                        row[3]=propagate(t,net,layer,state,(k,v),angle,src,ii,target)
                        replay[l,j]=(row[3][:,0]!=y[ii[:,None],loc]).sum()
                    row[0]=y[:,:small.shape[1]].contiguous()
                log('B'+str(l),l+1,41)
                if l>=12:require(not replay[l].any().item(),'packed suffix not identical '+str(replay[l].sum().item()))
        E=t.cat([r[3][:,:,-1]for r in chunks])
        data=dict(score=score55(t,net,E,log).reshape(-1,2,2,2,2,8,15),
            dose=dose.cpu().numpy(),replay=replay.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**data)
        require(np.array_equal(data['score'][...,0,:],field('survey')['score'][start:]),'unchanged F')
        require(all(np.isfinite(v).all()for v in data.values()),'finite')
        for i,j in ([(2,3),(4,5),(6,7)] if mode=='components'else [(2,3),(5,6)]):
            require(np.allclose(data['dose'][...,i],data['dose'][...,j],rtol=5.e-5,atol=1.e-7),'paired dose')
def plan(mode):
    return protocol(mode,dict(SPEC,cuda=True,mode=mode,arms=('F cut same wrong val wrongVal mass wrongMass'if mode=='components'else 'F hCut hSame hWrong jCut jSame jWrong sham'),
       boundary="B12 through B35 inclusive. Only 7 post-name rows, named-source contribution. Native unmodified reference F, same masks and prefix positions. Self control unmodified at every block and native output must be bitwise. For all or H/J heads set U=M+signed D, M is true average within two recipient prompts of one form. Cut D=0. D from other alias within same list & order, scaled to recipient native contrast norm jointly over seven slots and affected heads per block, same/wrong use opposite sign. Component transfers use just conditional V or mass difference, scaled to same target norm. Does not recover identity autonomously; identities select the donor in this diagnostic. No output labels in intervention.",
       metric="E on order-averaged two-subject contrast; G=1-E/Ecut; sign advantage W is fraction closer for right vs reversed across pairs. Evidence for local transfer only if simultaneous 95% cluster lower G>0, W>.5, lower gain vs wrong>0 in both cue directions and both lists incl same color. Require H cut larger than J with comparable dose before head localization. Also check natural behavior gates. Log intervention power and rank alternatives separately."),
       ['survey','engine'],['panel','survey','freeze','measure'])
if __name__=='__main__':
    mode=sys.argv[-1]
    require(mode in ('heads','components'),'mode')
    gpu(plan(mode),collect,mode)
