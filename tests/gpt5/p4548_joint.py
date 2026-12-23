"""B0 forward experiment. Input spectra never fitted to test labels. Reuse P4544 fixed-shape driver conventions."""
from p4548_base import *
import p4543_replay as runner
ARMS=ARMS48
def step(*args):return runner.step(*args)
def initial(t,net,layer,x,mask,rot,kk,ii,fit,abc,span,tab,inds):
    q,k,v,h,b,op,fn=parts(t,net,layer,x,mask,rot)
    f=x+op(h);_,_,z,m=fn(f);F=f+m
    require(t.equal(F,layer(x,attention_mask=mask,position_embeddings=rot,use_cache=False)),'B0')
    peer=ii^1;loc=ii[:,None];sub=kk[:,:-1];width=sub.shape[1]
    def get(a):return a[peer[:,None],sub]
    def take(dz):return (dz.abs()*fit['down']).topk(2048,-1).indices[:,:,:256]
    p=x+op(b);_,_,zp,mp=fn(p)
    base=get(zp);P=get(p);truth=get(z).float()-base.float()
    oracle=take(truth)
    mark=t.zeros_like(truth,dtype=t.bool).scatter_(2,oracle,True)
    rows=[F[loc,sub],get(F),get(p+mp),P+get(m)]
    metrics=[];members={};details={'oracle':oracle.int(),'trueTop':truth.gather(2,oracle)}
    def edit(dz,idx):
        znew=base.scatter(2,idx,(base.gather(2,idx).float()+dz.gather(2,idx)).to(base.dtype))
        return P+layer.mlp.down_proj(pad(t,znew))[:,:width]
    def predict(name,dz):
        idx=take(dz);v0=dz.gather(2,idx);u=truth.gather(2,idx)
        hit=mark.gather(2,idx)&(v0!=0)
        # truth energy, full error, top-k truth energy, top-k estimation error,
        # estimated energy, overlap, signed inner product, nonzero count
        metrics.append(t.stack([sq(truth),sq(truth-dz),sq(u),sq(u-v0),sq(v0),hit.sum(2),dot(u,v0),(v0!=0).sum(2)],-1))
        if name in ('s484','context484'):
            details[name]=idx.short()
            details[name+'Val']=v0
            details[name+'Truth']=u
        if name=='full':details.update(picked=idx.int(),predictTop=v0)
        if name=='s484':members.update(dz=dz,idx=idx)
        rows.append(edit(dz,idx))
    def approx(vv):
        a=fit['beta']+fit['alpha']*vv.float()
        return get(fn(x+op(a.to(x.dtype)))[2]).float()
    def projected(i):
        return tab[inds,i].view(8,64,8,128).transpose(1,2).repeat_interleave(5,1)
    def md(i):
        vv=projected(i)
        return vv-vv[peer]
    vr=v[peer]
    anchor=approx(vr)
    for i,name in enumerate(ALTS):
        dv=v if name=='full' else vr.float()+md(i)
        predict(name,approx(dv)-anchor)
    both=projected(1)
    predict('both484',approx(both)-approx(both[peer]))
    rows.append(edit(members['dz'],oracle))
    rows.append(edit(truth*(members['dz']!=0),members['idx']))
    s=layer.self_attn.scaling
    def actual(value,allowed=mask,keys=k):
        a=t.nn.functional.scaled_dot_product_attention(q,keys,value.to(v.dtype),attn_mask=allowed,scale=s)
        r=x+op(a);_,_,zz,mm=fn(r)
        return get(zz).float(),get(r+mm)
    ar=t.arange(64,device=x.device);gap=ar[:,None]-ar[None,:]
    prev=span[:,None,None,:]&(gap>0)
    near=mask&(~prev|(gap==1))
    low=vr.float()+md(1)
    z0=actual(vr,near)[0]
    predict('context484',actual(low,near)[0]-z0)
    predict('contextFull',actual(v,near)[0]-z0)
    # Only prior name K. Keep actual donor self score. Re-evaluate both endpoints.
    # Only the previous key can differ under near. Separate even and odd query positions
    # so that current K remains native with exactly the same SDPA kernels.
    even=(ar%2==0)[None,None,:,None]
    def wrong(vv):
        out=[]
        for selected in (~even,even):
            k0=t.where(span[:,None,:,None]&selected,k[peer],k)
            out.append(t.nn.functional.scaled_dot_product_attention(q,k0,vv.to(v.dtype),attn_mask=near,scale=s))
        return get(fn(x+op(t.where(even,out[0],out[1])))[2]).float()
    predict('contextWrongK',wrong(low)-wrong(vr))
    details['metrics']=t.stack(metrics,2)
    details['B0']=t.stack([sq(truth),sq(get(F).float()-get(p+mp).float())],-1)
    causal=[]
    for vv0 in (vr.float()+md(0),low,vr.float()+md(2),v.float()-md(1),vr.float()+md(5),vr.float()+md(1).roll(1,-1)):
        a,state=actual(vv0)
        rows.append(state)
        causal.append(t.stack([sq(a-get(z).float()),sq(state.float()-get(F).float()),sq(a-base.float())],-1))
    details['causal']=t.stack(causal,2)
    require(len(rows)==len(ARMS),'arms')
    last=F[ii,kk[:,-1]][:,None,None].expand(-1,len(ARMS),-1,-1)
    return t.cat([t.stack(rows,1),last],2),details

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
        abc=[t.tensor(v,device="cuda")for v in masks(diff,same)]
        df,sm=[t.tensor(v,device='cuda') for v in (diff,same)]
        basis=np.load(D/'basis/local/basis.npz')
        keys=basis['keys']
        require(np.array_equal(keys,np.unique(tok[diff|same])),'vocabulary')
        tableIdx=np.searchsorted(keys,tok)
        ids0=t.tensor(np.where(diff|same,tableIdx,len(keys)),device='cuda')
        tab=t.tensor(np.pad(basis['table'],((0,1),(0,0),(0,0))),device='cuda')
        cfg=np.load(SRC43/'rank/local/fixed.npz')
        fit={k:t.tensor(v,device='cuda') for k,v in cfg.items()}
        fit['alpha']=fit['alpha'].float()[None,:,None,None];fit['beta']=fit['beta'].float().reshape(1,40,1,128)
        names=[];details={};traces=[];timeline=[];values={};control=[0,1,4,5]
        for l in range(40):
            check_write(d,128*2**20)
            with net.block(l)as layer:
                table=t.cat(hs);tr=[];te=[]
                if l==12:
                    names=[v[:,:,-1:].contiguous()for v in names]
                    z=old.bits(t.cat(names).squeeze(2))
                    require(np.array_equal(z[:,:4],np.load(src/'hs12.npy',mmap_mode='r')[:,control]),'hs12 replay')
                    mid=np.concatenate([measure(unpack(c0))for c0 in np.array_split(z,75)])
                    np.save(d/'hs12.npy',z[:,[18]])
                if l==28:final=[v[:,None,None].repeat(1,A,1,1) for v in table[jj,fin].split(8)]
                for at,kk in enumerate(slots):
                    sl=slice(at*8,at*8+8);x=table[jj[sl]];k=ends[sl];last=fin[sl]
                    if l==0:
                        y,aux=initial(t,net,layer,x,mask,rot,kk,ii,fit,[v[sl]for v in abc],(df[sl]|sm[sl]),tab,ids0[sl])
                        names.append(y)
                        retain=(df[sl]|sm[sl]).gather(1,kk[:,:-1])
                        for tag,v in aux.items():details.setdefault(tag,[]).append(v[retain].cpu().numpy())
                        if at%40==0:log('B0',at+1,len(slots))
                    elif l<12:
                        a=names[at]
                        require(t.equal(a[:,0],x[ii[:,None],kk]),'source B'+str(l))
                        sel=[v[sl].gather(1,kk[:,:-1])for v in abc]
                        # No path changes after source block.
                        te.append(energy(t,a[:,:,:-1],sel[0],sel[1]))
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
                    with np.load(d/'units.npz') as q0,np.load(SRC43/'replay/local/units.npz') as r0:
                        for k0 in ('row','pos','oracle','picked','predictTop','trueTop'):
                            require(np.array_equal(q0[k0],r0[k0]),'B0 exact '+k0)
                if 1<=l<12:
                    timeline.append(t.cat(te).cpu().numpy())
                    z=t.cat(tr).cpu().numpy();traces.append(z)
                    require(np.allclose(z[:,:,:4],ref['traces'][l][:,:,control],atol=2e-5,rtol=1e-4),'trajectory '+str(l))
                del table
                for i,x in enumerate(hs):hs[i]=old.apply(layer,x,mask,rot)
                log('B'+str(l),l+1,41)
        y=t.cat(final).squeeze(2);out=old.bits(y)
        require(np.array_equal(out[:,:4],np.load(src/'h40.npy',mmap_mode='r')[:,control]),'h40 replay')
        np.save(d/'h40.npy',out[:,[18]])
        data=dict(V28=old.bits(t.cat(values[28])),V30=old.bits(t.cat(values[30])),
             read=np.concatenate([read8(t,net,w).cpu().numpy()for w in y.split(128)]),native=native_scores(t,net,y,log),
             raw=raw,ix=ix,traces=np.stack(traces),timeline=np.stack(timeline),mid=mid)
        np.savez(d/'intervene.npz',**data)
        for k in ['V28','V30','native']:require(np.array_equal(data[k][:,:4],ref[k][:,control]),k)
        with np.load(SRC43/'replay/local/intervene.npz') as old0:
            require(np.array_equal(data['native'][:,7],old0['native'][:,12]),'full recovery')
        log('done',41,41)

if __name__=='__main__':
    layout=layout42()
    p=protocol('joint',dict(SPEC48,cuda=True,seconds=3000,
        numeric='Inputs aligned by token index. Subspace actions computed FP64, applied as FP32 V differences before native projections. Native full endpoints. Vrest carries the native rounding residual. contextWrongK parity-split native SDPA keeping self K. Adaptive dev output has <=441 train tokens, basis completion may be arbitrary. No zero-delta indices counted toward overlap. Causal and prediction arms share the same run.'),['joint'],['basis'])
    p.update(rows=layout[1].tolist(),nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[2]])),.1))
    require(p['nominal']['pass'],'eligibility')
    runner.ARMS=ARMS
    gpu(p,run,layout)
