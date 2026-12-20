"""Keep exact projection shapes. First four unmodified controls must match saved P4542 arrays, store only new state columns."""
import p4543_replay as runner
from p4544_base import *
def step(*args):return runner.step(*args)
def execute(p,layout,initial,clamp):
    global ARMS
    ARMS=p['design']['arms']
    before=runner.ARMS
    require(len(ARMS)%8==0 and ARMS[:4]==before[:4],'controls')
    try:
        runner.ARMS=ARMS
        gpu(p,run,layout,initial,clamp)
    finally:runner.ARMS=before
def run(p,d,layout,initial,clamp):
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
        cfg=np.load(SRC43/'rank/local/fixed.npz')
        fit={k:t.tensor(v,device='cuda') for k,v in cfg.items()}
        fit['alpha']=fit['alpha'].float()[None,:,None,None];fit['beta']=fit['beta'].float().reshape(1,40,1,128)
        names=[];details={};traces=[];timeline=[];values={};control=[0,1,4,5]
        for l in range(40):
            check_write(d,int(1.6*2**30))
            with net.block(l)as layer:
                table=t.cat(hs);tr=[];te=[]
                if l==12:
                    names=[v[:,:,-1:].contiguous()for v in names]
                    z=old.bits(t.cat(names).squeeze(2))
                    require(np.array_equal(z[:,:4],np.load(src/'hs12.npy',mmap_mode='r')[:,control]),'hs12 replay')
                    np.save(d/'hs12.npy',z[:,4:])
                if l==28:final=[v[:,None,None].repeat(1,A,1,1) for v in table[jj,fin].split(8)]
                for at,kk in enumerate(slots):
                    sl=slice(at*8,at*8+8);x=table[jj[sl]];k=ends[sl];last=fin[sl]
                    if l==0:
                        y,aux=initial(t,net,layer,x,mask,rot,kk,ii,fit,[v[sl]for v in abc],(df[sl]|sm[sl]))
                        names.append(y)
                        retain=(df[sl]|sm[sl]).gather(1,kk[:,:-1])
                        for tag,v in aux.items():details.setdefault(tag,[]).append(v[retain].cpu().numpy())
                        if at%100==0:log('B0',at+1,len(slots))
                    elif l<12:
                        a=names[at]
                        require(t.equal(a[:,0],x[ii[:,None],kk]),'source B'+str(l))
                        sel=[v[sl].gather(1,kk[:,:-1])for v in abc]
                        clamp(t,a,l,sel)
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
                if 1<=l<12:
                    timeline.append(t.cat(te).cpu().numpy())
                    z=t.cat(tr).cpu().numpy();traces.append(z)
                    require(np.allclose(z[:,:,:4],ref['traces'][l][:,:,control],atol=2e-5,rtol=1e-4),'trajectory '+str(l))
                del table
                for i,x in enumerate(hs):hs[i]=old.apply(layer,x,mask,rot)
                log('B'+str(l),l+1,41)
        y=t.cat(final).squeeze(2);out=old.bits(y)
        require(np.array_equal(out[:,:4],np.load(src/'h40.npy',mmap_mode='r')[:,control]),'h40 replay')
        np.save(d/'h40.npy',out[:,4:])
        data=dict(V28=old.bits(t.cat(values[28])),V30=old.bits(t.cat(values[30])),
             read=np.concatenate([read8(t,net,w).cpu().numpy()for w in y.split(128)]),native=native_scores(t,net,y,log),
             raw=raw,ix=ix,traces=np.stack(traces),timeline=np.stack(timeline))
        np.savez(d/'intervene.npz',**data)
        for k in ['V28','V30','native']:require(np.array_equal(data[k][:,:4],ref[k][:,control]),k)
        log('done',41,41)
