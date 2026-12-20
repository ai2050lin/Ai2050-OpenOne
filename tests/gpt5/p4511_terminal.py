"""Test the causal role of the pre-head terminal state in part modulation."""
from p4511_cross import *
from p4511_conditional import PART
RT11=BASE11/'terminal';T11=RT11/'local'
GROUPS=['original','swap19','swap23','swap27','scalar','complement','rotateScalar','rotateFull']
def terminal_plan():
    return dict(scope=SCOPE11,phase=4511,receipt=None,cross=file_sha(D11/'index.json'),conditional=file_sha(PART/'local'/'index.json'),
       code=file_sha(Path(__file__)),groups=GROUPS,order=['self','peer','selfOtherPart','peerOtherPart'],
       goal='After observational hs27 result, test whether swapping only the receiver terminal suffices for switching parts. No weight or single-fact edit. Same donors held fixed at B28 and B30 across recipient changes. No prior experiment on this factorial contrast.',
       protocol='Change natural terminal at hs19,23 or 27 to same species same name other part. Original prefix KV except the final slot. At 27 also transfer only projection of actual terminal difference on fruit minus flower mean from card in other families, transfer remainder, rotate projected and full deltas by one coordinate. Dose measured immediately at hidden state. All arms keep fixed absolute native donor H6 and H5, both donor parts. Recompute any later part reads. Native BF16 through B27, separate tail FP32 from B28. Anchors cross arms 0,1,16,17.',
       criteria='For fixed donor part measure congener contrast (peer minus own) and change from recipient flower to fruit. Swap E first by flower row and last via fruit row; remaining path includes all nonterminal part-conditioned prefix reads. Require each direction R>.50 signed lower>.50 gain>=.10 lower>0 vs complement path same order, and gain over rotated full dose for 27. For scalar compare to swap27 (not total) and to total, R>.50 signed lower>.5 gain>=.10 lower>0 vs remainder and rotated. Matched [.95,1.05], nonzero >=.99. All ten panels both directions, both donor parts, both frames, both precisions. H19,23 secondary. Check 9998 and three other units separately. 4000 family draws seed4475. Exposed. Anchors exact native first15, FP32 <1e-4.',
       budget='CUDA 2700s, <=1096 MiB output, workspace gate 1800 MiB. Freeze before observation.')
def directions(q):
    A=f64(load_trace(27)['end']).astype(float).reshape(2,85,2,4,-1)[0]
    f=fam(q);out=np.zeros((85,5120))
    for h in set(f):
        z=A[f!=h].mean((0,2));v=z[1]-z[0]
        out[f==h]=v/np.linalg.norm(v)
    return np.tile(out.repeat(8,0),(2,1)).astype('f')
def adjust(t,x,v):
    delta=x[t.arange(8,device=x.device)^4].float()-x.float()
    p=(delta*v).sum(1,keepdim=True)*v
    z=t.stack([delta,p,delta-p,p.roll(1,1),delta.roll(1,1)],1)
    y=(x[:,None].float()+z).to(x.dtype)
    need(t.equal(y[:,0],x[t.arange(8,device=x.device)^4]),'swap')
    return y.repeat_interleave(4,1),(y.float()-x[:,None].float()).norm(dim=2)
def put(H,l,donor):
    i=128*HEAD[l];H[:,:,i:i+128]=donor.to(H.dtype)
def advance(t,net,layer,X,meta,cache,l,donor,items):
    att=layer.self_attn;keep=[]
    for i,((mask,rot),(k,v)) in enumerate(zip(meta,cache)):
        y=X[8*i:8*i+8]
        q0,k0,v0=net.qkv(layer,y,tuple(s[:,-1:].float() for s in rot))
        k=k.repeat_interleave(net.G,1).float();v=v.repeat_interleave(net.G,1).float()
        z=q0@k.transpose(-2,-1);z[:,:,:,-1]=(q0*k0).sum(-1)
        z=(z*att.scaling).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
        out=z[:,:,:,:-1]@v[:,:,:-1]+z[:,:,:,-1:]*v0
        H=out.transpose(1,2).reshape(8,32,-1).contiguous()
        if donor is not None:put(H,l,donor[i*8:i*8+8])
        keep.append(H)
    x=X+att.o_proj(t.cat(keep))
    return t.cat([mlp(t,layer,y,l,items) for y in x.split(80)])

def compute_t11(q):
    t,old,log=gpu_entry(T11)
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,testrows(q))
        m=rowmap(q)
        ids=t.as_tensor(np.column_stack([m[:,0,:2],m[:,2,:2]]),device='cuda')
        np.save(T11/'donors.npy',ids.cpu().numpy())
        V=directions(q);np.save(T11/'direction.npy',V);V=t.from_numpy(V).cuda()
        extra={};measures=[];peer=t.arange(8,device='cuda')^4
        for l in range(40):
            quota(T11);cache=[];na=[];fp=[];donor=None
            if l==19:ends=[s[:,-1:].repeat(1,32,1) for s in states]
            if l==28:Y=t.cat(ends).float().contiguous()
            if l in HEAD:
                rawhead=t.from_numpy(np.load(probe.D/f'head{l}.npy')[:,0,:128].copy()).cuda().view(t.bfloat16)
                donor=rawhead[ids].repeat(1,8,1)
            with net.block(l) as layer:
                att=layer.self_attn
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<19:continue
                    sl=slice(j*8,j*8+8)
                    if l in (19,23):
                        off=4 if l==19 else 8
                        ends[j][:,off:off+4]=raw[peer,-1:]
                    if l==27:
                        val,dose=adjust(t,raw[:,-1],V[sl]);ends[j][:,12:32]=val;measures.append(dose)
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
                if l==34:np.savez(T11/'units.npz',dose=t.cat(measures).cpu().numpy(),native=t.cat(na).cpu().numpy(),tail32=t.cat(fp).cpu().numpy())
                if l%4==0 or l>=18:log('B'+str(l),l+1,41)
        tr.finish(T11,t,net,t.cat(ends),Y);log('done',41,41)
def anchor_t():
    a=np.load(T11/'scores.npz');base=np.load(D11/'scores.npz');r={}
    for k in ['native','tail32']:
        e=float(abs(a[k][:,:4,:15]-base[k][:,[0,1,16,17],:15]).max())
        need(e<(1e-12 if k=='native' else 1.e-4) and np.isfinite(a[k]).all(),k+' anchor '+str(e))
        r[k]=e
    return r
def check_t():
    ix=read(T11/'index.json')
    need(ix['state']=='completed' and ix['files']==src.inventory(T11) and ix['anchors']==anchor_t() and
        ix['plan']==file_sha(RT11/'offline_plan.json')==digest(terminal_plan()),'terminal integrity')
    return ix
def main():
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['local','check']);a=arg.parse_args().action
    q=check11();verify11(design11(q));plan=terminal_plan()
    need(read(PART/'local'/'index.json')['files']==src.inventory(PART/'local'),'prior')
    if a=='local':
        RT11.mkdir(exist_ok=True);b.host.freeze(RT11/'offline_plan.json',plan)
        print(parent.now(),'frozen',digest(plan),flush=True)
        with GpuLease():
            T11.mkdir();os.environ.update(AI2050_TEST_WORK_DIR=str(T11))
            ix=dict(start=parent.now(),state='failed',plan=digest(plan))
            try:
                compute_t11(q);ix['anchors']=anchor_t();ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(files=src.inventory(T11),end=parent.now());save(T11/'index.json',ix)
    print(parent.now(),check_t()['anchors'],file_sha(T11/'index.json'))
if __name__=='__main__':main()
