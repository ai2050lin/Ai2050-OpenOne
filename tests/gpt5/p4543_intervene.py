"""B0 interventions. Index native units after gated multiplication and before down projection."""
from p4543_base import *
def initial(t,net,layer,x,mask,rot,kk,ii,fit):
    # D indexes the donor by aligned rows, R the recipient. All but F have donor embeddings.
    peer=ii^1;loc=ii[:,None];sub=kk[:,:-1];w=sub.shape[1];att=layer.self_attn
    q,k,v,h,b,op,fn=parts(t,net,layer,x,mask,rot)
    F=x+op(h);gf,uf,zf,mf=fn(F);F=F+mf
    require(t.equal(F,layer(x,attention_mask=mask,position_embeddings=rot,use_cache=False)),'B0')
    # At donor row b uses paired recipient V, original donor Q,K.
    y=x+op(b);g,u,z,m=fn(y)
    def get(e):return e[peer[:,None],sub]
    def own(e):return e[loc,sub]
    y0=get(y);m0=get(m);W=get(mf);P=y0+m0
    G,U,Z=map(get,(gf,uf,zf));G0,U0,Z0=map(get,(g,u,z))
    # Exact same-position switch in actual attention with all other positions controlled.
    # Only the specified receiver state is kept. Includes key normalization and causal weighting.
    def hybrid(base,new):
        res=base[peer].contiguous()
        donor=peer[:,None]
        out=[]
        for j in range(w):
            slot=sub[:,j];saved=res[ii,:,slot].clone()
            res[ii,:,slot]=new[ii,:,slot]
            val=t.nn.functional.scaled_dot_product_attention(q,k,res,attn_mask=mask,scale=att.scaling)
            out.append(val[ii,:,slot])
            res[ii,:,slot]=saved
        bag=t.zeros_like(h);bag[loc,:,sub]=t.stack(out,1)
        r=x+op(bag)
        return get(r+fn(r)[3])
    selfRead=hybrid(v,v)
    # for previous-only start with donor V and put the receiver V at the current row
    priorRead=hybrid(v[peer],v[peer])
    def approx(value):
        a=fit['beta']+fit['alpha']*value
        return get(fn(x+op(a.to(x.dtype)))[2])
    estD=approx(v.float());estP=approx(v[peer].float())
    delta=estD.float()-estP.float()
    zraw=fn(x)[2]
    embed=get(zraw).float()-own(zraw).float()
    actual=Z.float()-Z0.float()
    def top(delta):
        return (delta.abs()*fit['down']).topk(2048,-1,sorted=True).indices
    oracle=top(actual);pred=top(delta)
    def edit(change,indices):
        z=Z0.clone()
        if indices.ndim==1:indices=indices.expand(*z.shape[:2],-1)
        z.scatter_(2,indices,(Z0.gather(2,indices).float()+change.gather(2,indices)).to(z.dtype))
        return z
    def patch(idx):
        if idx.ndim==1:idx=idx.expand(*Z.shape[:2],-1)
        return Z0.scatter(2,idx,Z.gather(2,idx))
    def drop(idx):
        if idx.ndim==1:idx=idx.expand(*Z.shape[:2],-1)
        return Z.scatter(2,idx,Z0.gather(2,idx))
    sel=fit['pick'][:256];p=pred[:,:,:256];o=oracle[:,:,:256]
    vals=[G*U0,G0*U,patch(sel),patch(fit['random']),patch(fit['active'][:256]),patch(o),edit(delta,p),
          edit(delta,pred),(Z0.float()+delta).to(x.dtype),patch(oracle),drop(p),drop(o),
          edit(t.roll(delta,1,-1),(p+1)%delta.shape[-1]),edit(embed,top(embed)[:,:,:256]),patch(sel[:1]),drop(sel),
          patch(fit['pick'][:2048]),edit(delta,p[:,:,:64])]
    down=layer.mlp.down_proj
    def projection(z):
        return down(pad(t,z))[:,:w]
    require(t.equal(projection(Z),W) and t.equal(projection(Z0),m0),'projection')
    patchM=[projection(z)for z in vals]
    clean=own(F)
    states=t.stack([clean,get(F),P,y0+W,selfRead,priorRead,*[y0+c for c in patchM]],1)
    endpoint=F[ii,kk[:,-1]][:,None,None].expand(-1,len(ARMS),-1,-1)
    def measure(y,ref):
        return t.stack([sq(y-ref),sq(ref),sq(y),dot(y,ref)],-1)
    moments=t.stack([measure(a.float()-m0.float(),W.float()-m0.float()) for a in patchM],2)
    metrics=t.stack([measure(a,b0) for a,b0 in [
        (delta,actual),(embed,actual),(estD.float(),Z.float()),(estP.float(),Z0.float()),
        ((G.float()-G0.float())*U0.float(),actual),((U.float()-U0.float())*G0.float(),actual),
        ((G.float()-G0.float())*U0.float()+(U.float()-U0.float())*G0.float(),actual),
        (get(v.transpose(1,2).flatten(2)).float()-own(v.transpose(1,2).flatten(2)).float(),get(v.transpose(1,2).flatten(2)).float())
        ]],2)
    return t.cat([states,endpoint],2),dict(picked=p.int(),oracle=o.int(),metrics=metrics,mlp=moments,
            trueTop=actual.gather(2,o),predictTop=delta.gather(2,p),onPred=actual.gather(2,p),
            alpha=get(diagonal(t,q,k,mask,att).transpose(1,2)))
def step(t,net,layer,y,x,mask,rot,slots,ii,vlink=None):
    # Compress only independent linear/MLP work. SDPA still sees the original 64 token causal mask and angles.
    w=slots.shape[1];loc=ii[:,None];A=len(ARMS)
    def expand(a):
        a=a.flatten(1,2)
        return t.nn.functional.pad(a,(0,0,0,(-a.shape[1])%64)).reshape(-1,64,a.shape[-1])
    def undo(a):return a.reshape(8,-1,a.shape[-1])[:,:A*w].reshape(8,A,w,-1)
    ang=tuple(expand(z[loc,slots][:,None].expand(-1,A,-1,-1))for z in rot)
    Q,K,V=net.qkv(layer,expand(y),ang)
    def seq(x):return undo(x.transpose(1,2).flatten(2)).reshape(8,A,w,40,128)
    Q,K,V=map(seq,(Q,K,V))
    _,k,v=net.qkv(layer,x,rot)
    row=t.arange(64,device='cuda');pos=slots.repeat(8,1)
    def take(a,s):return a[:,s:s+8].transpose(0,1).reshape(64,w,40,128)
    def fill(a,b,s):
        z=a.repeat(8,1,1,1);z[row[:,None],:,pos]=take(b,s);return z
    hs=[]
    for s in range(0,A,8):
        q=fill(k,Q,s);keys=fill(k,K,s);values=fill(v,V,s)
        if vlink is not None:
            val,kpos,h=vlink
            if s==0:require(t.equal(val[:,0],v[ii,h,kpos]),'natural V')
            values[row,h,kpos.repeat(8)]=val[:,s:s+8].transpose(0,1).reshape(64,128)
        out=t.nn.functional.scaled_dot_product_attention(q,keys,values,attn_mask=mask.repeat(8,1,1,1),scale=layer.self_attn.scaling)
        hs.append(out[row[:,None],:,pos].view(8,8,w,5120).transpose(0,1))
    u=y+undo(layer.self_attn.o_proj(expand(t.cat(hs,1))))
    return u+undo(layer.mlp(layer.post_attention_layernorm(expand(u))))
def run(p,d,layout):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout
    t,old,log=engine.gpu_entry(d,seconds=3000);u0=np.r_[u,u[:(-len(u))%8]]
    src=SRC/'chain/local';ref=np.load(src/'chain.npz')
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];A=len(ARMS)
        hs,pos,mask,rot=prepare(t,net,dict(meta=dict(qid=X['meta']['qid'][u0])))
        ii=t.arange(8,device='cuda');jj=t.tensor(j,device='cuda');ends=t.tensor(end,device='cuda');fin=t.cat(pos)[jj]
        sizes=(diff|same).sum(1).reshape(-1,8).max(1)
        slots=[e[:,None]-t.arange(int(sz),-1,-1,device='cuda')for e,sz in zip(ends.split(8),sizes)]
        df,sm=[t.tensor(v,device='cuda') for v in (diff,same)]
        cfg=np.load(D/'rank/local/fixed.npz')
        fit={k:t.tensor(v,device='cuda') for k,v in cfg.items()}
        fit['alpha']=fit['alpha'].float()[None,:,None,None];fit['beta']=fit['beta'].float().reshape(1,40,1,128)
        names=[];details={};traces=[];values={};control=[0,1,4,5]
        for l in range(40):
            check_write(d,2*2**30)
            with net.block(l)as layer:
                table=t.cat(hs);tr=[]
                if l==12:
                    names=[v[:,:,-1:].contiguous()for v in names]
                    z=old.bits(t.cat(names).squeeze(2))
                    require(np.array_equal(z[:,:4],np.load(src/'hs12.npy',mmap_mode='r')[:,control]),'hs12 replay')
                    np.save(d/'hs12.npy',z)
                if l==28:final=[v[:,None,None].repeat(1,A,1,1) for v in table[jj,fin].split(8)]
                for at,kk in enumerate(slots):
                    sl=slice(at*8,at*8+8);x=table[jj[sl]];k=ends[sl];last=fin[sl]
                    if l==0:
                        y,aux=initial(t,net,layer,x,mask,rot,kk,ii,fit)
                        names.append(y)
                        retain=(df[sl]|sm[sl]).gather(1,kk[:,:-1])
                        for tag,v in aux.items():details.setdefault(tag,[]).append(v[retain].cpu().numpy())
                        if at%100==0:log('B0',at+1,len(slots))
                    elif l<12:
                        a=names[at]
                        require(t.equal(a[:,0],x[ii[:,None],kk]),'source B'+str(l))
                        tr.append(energy(t,a[:,:,:-1],df[sl].gather(1,kk[:,:-1]),sm[sl].gather(1,kk[:,:-1])))
                        y=step(t,net,layer,a,x,mask,rot,kk,ii)
                        if l<4:y[:,1:,-1]=y[:,:1,-1].clone()
                        names[at]=y
                    elif l<=30:
                        a=names[at]
                        require(t.equal(a[:,0,0],x[ii,k]),'end B'+str(l))
                        if l in HEAD:
                            val=layer.self_attn.v_proj(layer.input_layernorm(pad(t,a.squeeze(2))))[:,:A,128:256].contiguous()
                            values.setdefault(l,[]).append(val)
                        if l<30:names[at]=step(t,net,layer,a,x,mask,rot,k[:,None],ii)
                    if l>=28:
                        link=(val,k,HEAD[l]) if l in HEAD else None
                        final[at]=step(t,net,layer,final[at],x,mask,rot,last[:,None],ii,link)
                if l==0:
                    np.savez(d/'units.npz',**{k:np.concatenate(a)for k,a in details.items()},row=np.where(diff|same)[0],pos=np.where(diff|same)[1])
                    del details
                if 1<=l<12:
                    z=t.cat(tr).cpu().numpy();traces.append(z)
                    require(np.allclose(z[:,:,:4],ref['traces'][l][:,:,control],atol=2e-5,rtol=1e-4),'trajectory '+str(l))
                del table
                for i,x in enumerate(hs):hs[i]=old.apply(layer,x,mask,rot)
                log('B'+str(l),l+1,41)
        y=t.cat(final).squeeze(2);out=old.bits(y)
        require(np.array_equal(out[:,:4],np.load(src/'h40.npy',mmap_mode='r')[:,control]),'h40 replay')
        np.save(d/'h40.npy',out)
        data=dict(V28=old.bits(t.cat(values[28])),V30=old.bits(t.cat(values[30])),
             read=np.concatenate([read8(t,net,w).cpu().numpy()for w in y.split(128)]),native=native_scores(t,net,y,log),
             raw=raw,ix=ix,traces=np.stack(traces))
        np.savez(d/'intervene.npz',**data)
        for k in ['V28','V30','native']:require(np.array_equal(data[k][:,:4],ref[k][:,control]),k)
        log('done',41,41)
if __name__=='__main__':
    layout=layout42();p=protocol(sys.argv[1],dict(**SCOPE,runtime='3000s max, compact same-position projections, replay controls. W, P and restore all re-run only to check numerical equivalence.'),['intervene'],['rank'])
    p.update(rows=layout[1].tolist(),nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[2]])),.10))
    require(p['nominal']['pass'],'eligibility')
    gpu(p,run,layout)
