"""FP32 finite residual increments with independent switches at the original name positions."""
from p4496_base import *
from p4496_field import norm,operands,nonlinear,advance,flags0
def collect(d,q,arms,gate=nonlinear,meta=None):
    t,old,log=runner(d);nArm=len(arms)
    t.set_num_threads(3)
    with t.no_grad():
        net=old.Stream(q['snapshot'])
        states,meta0,row,col,valid,bins,angles,mat,devpos,h=tr95.setup(t,old,net,q)
        def take(xs):return t.cat(xs)[row[:,None],col]
        need(min(parent.ram())>2**30*6+680*10*nArm*5120*4,'RAM')
        # Host workspace. Only one small name batch and layer live on CUDA.
        buf=t.zeros((680,10,nArm,5120),dtype=t.float32,device='cpu')
        sizes=valid.sum(-1).cpu().numpy()
        groups=[]
        for start in (0,340):
            order=np.argsort(sizes[start:start+340],kind='stable')+start
            for j in range(0,340,12):
                ids=order[j:j+12].copy()
                groups.append((start//340,t.from_numpy(ids),t.tensor(ids,device='cuda'),int(sizes[ids].max())))
        dose=t.tensor([a['dose'] for a in arms],device='cuda')[None,None,:,None]
        spin=t.tensor([a.get('spin',False) for a in arms],device='cuda')[None,None,:,None]
        full=next(i for i,a in enumerate(arms) if a['key']=='joint')
        errs=[];changes=[];curve=[]
        for l in range(31):
            with net.block(l) as layer:
                layer.requires_grad_(False)
                if l<5:
                    tr95.clean(t,old,layer,states,meta0,False)
                    if l==4:log('prefix',5,31)
                    continue
                x=take(states)
                flags=flags0(t,arms,l)
                if l in HEAD:
                    a=layer.self_attn;p=128*(HEAD[l]//net.G);sl=slice(p,p+128)
                    ln=layer.input_layernorm
                    val=a.v_proj(ln(x))[...,sl].float()
                    orig=t.tensor(packet(l,q)[2],device='cuda',dtype=t.float32)[row]
                    need(t.equal(val[valid],orig[valid]),'V parity')
                    out=t.zeros((680,10,nArm,128),device='cuda')
                    w=a.v_proj.weight[sl].float()
                    for _,ii,ix,n in groups:
                        _,dv=norm(t,ln,x[ix,:n,None].float(),buf[ii,:n].cuda(),flags['R'])
                        out[ix,:n]=(dv@w.T)*valid[ix,:n,None,None]
                    changes.append(merge(t,q,l,out))
                    del out
                if l==30:break
                pref=[]
                for start in [0,340]:
                    r=int(row[start]);u=int(col[start,0]);r0=r%8
                    _,k,v=net.qkv(layer,states[r//8],meta0[r//8][1])
                    pref.append(tuple(z[r0:r0+1,:,u-int(h[start]):u].float() for z in (k,v)))
                mids,pre=tr95.clean(t,old,layer,states,meta0,l<13)
                if l<13:
                    mu=mat@t.cat(mids[:DEV//8])[devpos].float()
                    sub=-.5*(take(mids).float()-mu[bins.clamp_max(99)])
                    del mu
                del mids,pre
                layer.float()
                e=t.empty((680,nArm),device='cuda')
                for j,(g,ii,ix,n) in enumerate(groups):
                    z=buf[ii,:n].cuda()
                    if l>5:
                        z,err=advance(t,net,l,layer,x[ix,:n].float(),z,
                                tuple(a0[ix,:n] for a0 in angles),pref[g],flags,full if j==0 else None,gate,meta)
                        if j==0:
                            need(err<.001,'finite local '+str([l,err]))
                            errs.append(err)
                    if l<13:
                        add=sub[ix,:n,None]
                        z+=dose*t.where(spin,add.roll(1,-1),add)
                    z*=valid[ix,:n,None,None]
                    buf[ii,:n]=z.cpu()
                    e[ix]=z.square().sum((1,3))
                curve.append(e.cpu().numpy())
                fail=np.flatnonzero(~np.isfinite(curve[-1]).all(0))
                if len(fail):log('unstable_'+','.join(arms[k]['key'] for k in fail),l+1,31)
                if l<13:del sub
                del x,pref,z
                if l in (6,10,13,20,26,28,29):t.cuda.empty_cache()
                log('B'+str(l),l+1,31)
        out=np.concatenate(changes,-1)

        np.save(d/'estimate.npy',out)
        np.save(d/'energy.npy',np.stack(curve))
        curve=np.stack(curve)
        invalid={}
        for j,a in enumerate(arms):
            bad=np.flatnonzero(~np.isfinite(curve[:,:,j]).all(1))
            ix=np.flatnonzero(~np.isfinite(out[:,j]).all(1))
            if len(ix) or len(bad):
                invalid[a['key']]=dict(first=int(bad[0]+5) if len(bad) else None,rows=ix.tolist())
        save(d/'source.json',dict(grid=digest(q),arms=arms,errors=errs,invalid=invalid))
        log('V',31,31)
