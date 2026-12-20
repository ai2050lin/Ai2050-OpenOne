"""P4511 post-hoc two-frame subspace test and assignment of the rise in part modulation."""
from verify_p4511_formation import basis
from p4511_transfer import *
from p4511_effects import norm
BR=BASE11/'basis';BD=BR/'local';BS=BASE11/'basis_score'
REF='c2c8ba7a547754c8ab9b8b0ac280547dfac72c44ec44c590eac69d7fcdad92ed'
def specb():
    return dict(scope=SCOPE11,phase=4511,receipt=None,input=REF,code=file_sha(Path(__file__)),
        groups=['original','E24','E25','E26','two','rest','AplusRotB','rewriteOnly'],
        purpose='After observing off-frame loss and hs25..27 growth. Distinguish mere change in state norm from causal transfer of a second template component. All old prompts. Both templates now in calibration, no held-frame claims.',
        protocol='Use terminal design with extra hs24..26 full swaps. At hs27 split actual displacement into orthogonal A(card), B(extra part of profile axis), remainder, all axes from other families. Compare A+B to A+rotated B (orthogonal to A, matching the second-component dose), A only, and profile direction alone. Test both fixed donor parts and both switch orders.',
        rule='Primary rewrite ten against full terminal hs27 effect: R>.5, signed lower>.5, gain>=.10 lower>0 vs remainder and >=.05 lower>0 vs A and A+rotated B, all 8 cells. Match added dose within 5% RMS with >=99% support. Compare profile-only to two; no unique subspace inference. Test also vs full part modulation as secondary. Early swaps: report all boundaries vs total for both frames, compare with terminal. No post hoc claim of mechanism by one layer. 4000 family draws, seed4475. CUDA 2700 s, 1096MiB estimate, 1800MiB workspace check, native anchor exact and tail32 <1e-4.')
def axes(q):
    b0=basis(q)
    a=b0['original'];z=b0['extra']
    r=np.roll(z,1,axis=1);r-=a*(a*r).sum(1,keepdims=True)
    r/=np.linalg.norm(r,axis=1,keepdims=True)
    return np.tile(np.stack([a,z,r,b0['rewrite']],1).astype('f').repeat(8,0),(2,1,1))
def shift(t,x,V):
    delta=x[t.arange(8,device=x.device)^4].float()-x.float()
    def proj(j):return (delta*V[:,j]).sum(1,keepdim=True)*V[:,j]
    a0=proj(0);b0=proj(1)
    ctrl=(delta*V[:,1]).sum(1,keepdim=True)*V[:,2]
    z=t.stack([a0+b0,delta-a0-b0,a0+ctrl,proj(3)],1)
    y=(x[:,None].float()+z).to(x.dtype)
    mid=(x.float()+a0).to(x.dtype).float()
    dose=t.cat([(y.float()-x[:,None].float()).norm(dim=2),(y[:,[0,2]].float()-mid[:,None]).norm(dim=2)],1)
    return y.repeat_interleave(4,1),dose
def gpu(q):
    t,old,log=gpu_entry(BD)
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,testrows(q))
        m=rowmap(q)
        ids=t.as_tensor(np.column_stack([m[:,0,:2],m[:,2,:2]]),device='cuda')
        np.save(BD/'donors.npy',ids.cpu().numpy())
        V=t.from_numpy(axes(q)).cuda()
        extra={};measures=[];peer=t.arange(8,device='cuda')^4
        for l in range(40):
            quota(BD);cache=[];na=[];fp=[];donor=None
            if l==24:ends=[s[:,-1:].repeat(1,32,1) for s in states]
            if l==28:Y=t.cat(ends).float().contiguous()
            if l in HEAD:
                rawhead=t.from_numpy(np.load(probe.D/f'head{l}.npy')[:,0,:128].copy()).cuda().view(t.bfloat16)
                donor=rawhead[ids].repeat(1,8,1)
            with net.block(l) as layer:
                att=layer.self_attn
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<24:continue
                    sl=slice(j*8,j*8+8)
                    if l in (24,25,26):
                        off=(l-23)*4
                        ends[j][:,off:off+4]=raw[peer,-1:]
                    if l==27:
                        val,dose=shift(t,raw[:,-1],V[sl]);ends[j][:,16:32]=val;measures.append(dose)
                    _,K,W=net.qkv(layer,raw,rot)
                    if l>=28:cache.append((K[:,::net.G].contiguous(),W[:,::net.G].contiguous()))
                    h=tr.attend(t,att,mask,*tr.terminal(t,net,layer,ends[j],rot),K,W)
                    if donor is not None:
                        i=128*HEAD[l];need(t.equal(h[:,0,i:i+128],rawhead[sl]),'free')
                        put(h,l,donor[sl])
                    x=tr.pack(t,ends[j])+att.o_proj(tr.pack(t,h))
                    ends[j]=mlp(t,layer,x,l,na)[:,:32].contiguous()
                    if l<39:need(t.equal(ends[j][:,0],states[j][:,-1]),'natural')
                if l>=28:
                    Y=advance(t,net,layer.float(),Y,meta,cache,l,donor,fp)
                    cache.clear();need(t.isfinite(Y).all(),'finite')
                if l==34:np.savez(BD/'units.npz',dose=t.cat(measures).cpu().numpy(),native=t.cat(na).cpu().numpy(),tail32=t.cat(fp).cpu().numpy())
                if l%4==0 or l>=23:log('B'+str(l),l+1,41)
        tr.finish(BD,t,net,t.cat(ends),Y);log('done',41,41)

def checkb(q):
    a=np.load(BD/'scores.npz');old=np.load(T11/'scores.npz')
    need(np.array_equal(np.load(BD/'donors.npy'),np.load(T11/'donors.npy')),'donors')
    r={}
    for k in ['native','tail32']:
        e=float(abs(a[k][:,:4,:15]-old[k][:,:4,:15]).max())
        need(np.isfinite(a[k]).all() and e<(1.e-12 if k=='native' else 1.e-4),'anchor')
        r[k]=e
    return r
def prep():
    q=check11();check_t()
    need(file_sha(BASE11/'complete.json')==REF,'prior')
    prev=read(BASE11/'complete.json');prior=read(BASE11/'audit.json')
    need(prev['prior']==file_sha(BASE11/'audit.json') and file_sha(HERE/'verify_p4511_formation.py')==prev['script'],'formation')
    need(all(file_sha(HERE/k)==v for k,v in prior['code'].items()),'P4511')
    return q
def check_run(q):
    ix=read(BD/'index.json')
    need(ix['state']=='completed' and ix['files']==src.inventory(BD) and ix['anchors']==checkb(q) and
        ix['plan']==file_sha(BR/'offline_plan.json')==digest(specb()),'replay')
    return ix
def launch_b():
    q=prep()
    BR.mkdir(exist_ok=True);b.host.freeze(BR/'offline_plan.json',specb())
    print(parent.now(),'frozen',digest(specb()),flush=True)
    with GpuLease():
        BD.mkdir();os.environ.update(AI2050_TEST_WORK_DIR=str(BD))
        ix=dict(start=parent.now(),state='failed',plan=digest(specb()))
        try:
            gpu(q);ix['anchors']=checkb(q);ix['state']='completed'
        except BaseException:
            ix['error']=traceback.format_exc();raise
        finally:
            ix.update(files=src.inventory(BD),end=parent.now());save(BD/'index.json',ix)
    print(parent.now(),check_run(q)['anchors'],file_sha(BD/'index.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['local','check'])
    if p.parse_args().action=='local':launch_b()
    else:print(check_run(prep())['anchors'])
