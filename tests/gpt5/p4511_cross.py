"""Full end-head swaps, not a decomposed estimate of the noun contribution."""
from p4511_base import *
def prepare(t,h,W,ids):
    # h is the old unmodified answer-column output, before O.
    raw=h[:,:128].float()
    bank=raw[ids]
    u=bank[:,0]
    mid=u.mean(1,keepdim=True)
    axis=(u[:,1::2]-u[:,::2])*.5
    def size(x):return (x@W.float().T).norm(dim=-1,keepdim=True)
    amp=size(axis);target=amp.min(1,keepdim=True).values
    def centered(v):
        v=v*target/size(v).clamp_min(1.e-14)
        return t.stack([mid-v,mid+v],2).flatten(1,2)
    adj=h[:,128:][ids[:,0,1:]].float()
    return t.cat([u,bank[:,1],u,u,bank[:,2],centered(axis),centered(axis.roll(1,2)),u[:,:1],adj],1)
def pin11(t,H,l,donors):
    i=128*HEAD[l];s=slice(i,i+128)
    H[:,:8,s]=donors[:,:8].to(H.dtype)
    j=8 if l==28 else 12
    H[:,j:j+4,s]=donors[:,j:j+4].to(H.dtype)
    H[:,16:28,s]=donors[:,16:28].to(H.dtype)
    H[:,29:32,i+128:i+256]=donors[:,29:32].to(H.dtype)
def doses(t,P,W):
    v=P[:,[1,3,21,23,25,27]].float()-P[:,[0,2,20,22,24,26]].float()
    return (v@W.float().T).norm(dim=-1).cpu().numpy()
def mlp(t,layer,x,l,items):
    ml=layer.mlp;y=layer.post_attention_layernorm(x)
    if l!=34:return x+ml(y)
    z=ml.act_fn(ml.gate_proj(y))*ml.up_proj(y)
    items.append(z[:,:32,TRIO+[9998]].float())
    return x+ml.down_proj(z)
def tail(t,net,layer,X,meta,cache,l,donor,items):
    att=layer.self_attn;keep=[]
    for i,((mask,rot),(k,v)) in enumerate(zip(meta,cache)):
        y=X[8*i:8*i+8]
        q0,k0,v0=net.qkv(layer,y,tuple(s[:,-1:].float() for s in rot))
        k=k.repeat_interleave(net.G,1).float();v=v.repeat_interleave(net.G,1).float()
        z=q0@k.transpose(-2,-1);z[:,:,:,-1]=(q0*k0).sum(-1)
        z=(z*att.scaling).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
        out=z[:,:,:,:-1]@v[:,:,:-1]+z[:,:,:,-1:]*v0
        H=out.transpose(1,2).reshape(8,32,-1).contiguous()
        if donor is not None:pin11(t,H,l,donor[i*8:i*8+8])
        keep.append(H)
    x=X+att.o_proj(t.cat(keep))
    return t.cat([mlp(t,layer,y,l,items) for y in x.split(80)])
@threadpool_limits.wrap(limits=3)
def compute(q):
    t,old,log=gpu_entry(D11)
    m=rowmap(q);np.save(D11/'map.npy',m)
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,testrows(q))
        ids=t.as_tensor(m,device='cuda')
        extra={}
        for l in range(40):
            quota(D11);cache=[];na=[];fp=[];donor=None
            if l==28:
                ends=[s[:,-1:].repeat(1,32,1) for s in states]
                Y=t.cat(ends).float().contiguous()
            with net.block(l) as layer:
                att=layer.self_attn
                if l in HEAD:
                    i=128*HEAD[l]
                    rawhead=t.from_numpy(np.load(probe.D/f'head{l}.npy')[:,0].copy()).cuda().view(t.bfloat16)
                    w=att.o_proj.weight[:,i:i+128]
                    donor=prepare(t,rawhead,w,ids)
                    extra['targets'+str(l)]=donor.cpu().numpy()
                    for mode,dt in [('native',t.bfloat16),('tail32',t.float32)]:
                        extra[mode+str(l)]=doses(t,donor.to(dt),w)
                    del w
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<28:continue
                    _,K,V=net.qkv(layer,raw,rot)
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous()))
                    h=tr.attend(t,att,mask,*tr.terminal(t,net,layer,ends[j],rot),K,V)
                    if l in HEAD:
                        need(t.equal(h[:,28,i:i+256],rawhead[8*j:8*j+8]),'donor replay')
                        pin11(t,h,l,donor[8*j:8*j+8])
                    x=tr.pack(t,ends[j])+att.o_proj(tr.pack(t,h))
                    ends[j]=mlp(t,layer,x,l,na)[:,:32].contiguous()
                    if l<39:need(t.equal(ends[j][:,28],states[j][:,-1]),'natural')
                if l>=28:
                    Y=tail(t,net,layer.float(),Y,meta,cache,l,donor,fp)
                    cache.clear();need(t.isfinite(Y).all(),'finite')
                if l==34:
                    extra.update(native=t.cat(na).cpu().numpy(),tail32=t.cat(fp).cpu().numpy())
                    np.savez(D11/'units.npz',**extra)
                if l%4==0 or l>=27:log('B'+str(l),l+1,41)
        tr.finish(D11,t,net,t.cat(ends),Y);log('done',41,41)
def check(q):
    a=np.load(D11/'scores.npz');old=np.load(D10/'scores.npz');u=np.load(D11/'units.npz')
    need(np.array_equal(rowmap(q),np.load(D11/'map.npy')),'row order')
    r={}
    for k in ['native','tail32']:
        e=float(abs(a[k][:,[28,1],:15]-old[k][:,:2,:15]).max())
        need(e<(1e-12 if k=='native' else 1.e-4) and np.isfinite(a[k]).all(),k+' anchor '+str(e))
        r[k]=e
        ref=np.load(D10/'detail.npz')
        need(np.allclose(u[k][:,[28,1],:3],ref[k+'_product'][:,:2],atol=1e-4),'trio')
        need(np.allclose(u[k][:,[28,1],3],ref[k+'_whiteUnit'][:,:2],atol=1e-4),'white')
    need(np.array_equal(a['native'][:,0,:15],a['native'][:,28,:15]),'self')
    return r
def fixture(q):
    import torch as t
    t.manual_seed(4511)
    ids=t.from_numpy(rowmap(q))
    with t.inference_mode():
        z=t.randn(N,256);w=t.randn(24,128);p=prepare(t,z,w,ids)
        need(p.shape==(N,32,128),'layout')
        for l in HEAD:
            H=t.zeros(8,32,1024)
            pin11(t,H,l,p[:8])
            i=HEAD[l]*128
            need(t.equal(H[:,1,i:i+128],z[ids[:8,0,1],:128]),'peer')
            need(t.equal(H[:,3,i:i+128],z[ids[:8,0,3],:128]),'peer alias')
            need(t.equal(H[:,29,i+128:i+256],z[ids[:8,0,1],128:]),'adjacent')
            need(H[:,28].count_nonzero()==0 and H[:,12 if l==28 else 8].count_nonzero()==0,'free')
        a=doses(t,p,w)
        need(np.allclose(a[:,2:3],a[:,2:],rtol=1e-5),'scale')
        print('fixture OK')
def main():
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['local','check','fixture']);a=arg.parse_args().action
    if a=='fixture':
        bind();quota(BASE11);return fixture(plan9()[1])
    q=check11();plan=design11(q)
    if a=='local':
        BASE11.mkdir(exist_ok=True);R11.mkdir(exist_ok=True);b.host.freeze(R11/'offline_plan.json',plan)
        print(parent.now(),'frozen',digest(plan),flush=True)
        with GpuLease():
            D11.mkdir();os.environ.update(AI2050_TEST_WORK_DIR=str(D11))
            ix=dict(start=parent.now(),state='failed',plan=digest(plan))
            try:
                compute(q);ix['anchors']=check(q);ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(files=src.inventory(D11),end=parent.now());save(D11/'index.json',ix)
    ix=verify11(plan);need(ix['anchors']==check(q),'check')
    print(parent.now(),ix['anchors'],file_sha(D11/'index.json'))
if __name__=='__main__':main()
