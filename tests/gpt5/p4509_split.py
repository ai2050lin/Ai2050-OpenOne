"""P4509 second acquisition. Use saved endpoint states, new crossed interventions at B34 only."""
import p4509_field as field
from p4509_field import *
import p4506_terminal as tr
R=BASE9/'split';L=R/'local'
TRIO=[8362,7339,15391]
SRC=['F','T','D','E','mlp','attention','rot_mlp','rot_attention']+[f'{k}{l}' for k in ['only','without','roll'] for l in range(28,34)]+['early','late','earlyA','lateA','E_noEarly','E_noLate']
CELLS=['F','T']+[k+'_'+s for k in ['k128','k16','trio','other13','other125','rotTrio','8362','7339','15391','r8362','r7339','r15391','scaledNorm','scaledRandom','scaled13'] for s in ['copy','restore']]
def design():
    return dict(scope=SCOPE9,phase=4509,offline=True,receipt=None,script=file_sha(Path(__file__)),origin=file_sha(D/'index.json'),
      parent=digest(plan9()[0]),study='Post hoc. Other-than-direct residual split at terminal B34. Rebuild MLP for each source. Probe the three high static-effect candidates also seen in P4493 under another treatment. Not blind.',
      levels=SRC,units=CELLS,trio=TRIO,
      steps='Use post attention and layer output at endpoints to obtain actual M increments B28..33. A=E-sum M includes all attention other than direct and rounding. Evaluate both on E effect; individual M increments with removal and shifted controls. True z interventions at down input incl top 128,16 and trio, complements and singletons. Scale negative output controls to realized perturbation, report degenerate inputs.',
      rule='Exposed. Primary ten centered, two frames single/double and both precisions. M and A vs E. For each M layer test add versus rotated, and removal from E vs E. Units compared to rest (except 9998) endpoint and 16 to test concentration. Same gates as field, copy and restore, realized RMS [.95,1.05] vs rotated or scaled control, require nonzero control support >=99% of nonzero cases. Comparisons without matched controls descriptive. Anchor native scores exact, tail FP32 <1e-4. CPU grouping bootstrap 4000 by family seed 4475. No additional claim of storage. Budget CUDA2700 seconds 128 MiB.')
def masks(t,device):
    a=np.load(D/'rank.npz');top=a['order'];need(set(TRIO)<=set(top[:16]),'membership')
    sets=[top[:128],top[:16],TRIO,[i for i in top[:16] if i not in TRIO],[i for i in top[:128] if i not in TRIO],
          a['by_norm'][:128],*[ [k] for k in TRIO],a['random'][:128]]
    return [t.tensor(v,device=device) for v in sets]
def branch(t,layer,x,m,d,groups,stats):
    # x is the [free, pair] residual. m gives six differences of actual MLP increments.
    n=len(x);ml=layer.mlp
    base=x[:,0].float()
    e=x[:,1].float()-base-d
    early=m[:,:3].sum(1);late=m[:,3:].sum(1)
    M=early+late;A=e-M
    # The early segment ends after B30, before the B31 input.
    H=stats['cut'];ea=H-d-early
    ss=[t.zeros_like(e),x[:,1].float()-base,d,e,M,A,M.roll(1,1),A.roll(1,1),*m.unbind(1),
        *(e[:,None]-m).unbind(1),*m.roll(1,2).unbind(1),early,late,ea,A-ea,e-early,e-late]
    sx=(base[:,None]+t.stack(ss,1)).to(x.dtype)
    sx[:,:2]=x
    pad=lambda a:tr.pack(t,a) if x.dtype==t.bfloat16 else a
    v=pad(sx)
    out=(v+ml(layer.post_attention_layernorm(v)))[:,:32].contiguous()
    # Preserve the matrix multiplication shape at both precisions.
    raw=pad(x.repeat(1,16,1));z0=layer.post_attention_layernorm(raw)
    z=ml.act_fn(ml.gate_proj(z0))*ml.up_proj(z0)
    orig=z[:,:2].clone()
    for j,idx in enumerate(groups):
        i=2+j*2;z[:,i:i+2,idx]=orig[:,:,idx].flip(1)
    need(t.equal(z[:,:32,9998],orig[:,:,9998].repeat(1,16)),'exclude')
    y=ml.down_proj(z)[:,:32].contiguous()
    def shift(i):return y[:,i:i+2].float()-y[:,:2].float()
    # Preserve the norm and control support separately for every question/direction.
    random=shift(20);norm=shift(12)
    for a,b0 in [(12,6),(20,14),(22,16),(24,18)]:
        y[:,a:a+2]=(y[:,:2].float()+shift(b0).roll(1,2)).to(x.dtype)
    factor=[]
    for a,b0,s in [(26,2,norm),(28,2,random),(30,6,shift(8))]:
        level=shift(b0).norm(dim=2);den=s.norm(dim=2)
        scale=level/den.clamp_min(1.e-12)
        factor.append(t.stack([level,den],2))
        y[:,a:a+2]=(y[:,:2].float()+scale[:,:,None]*s).to(x.dtype)
    prod=raw[:,:32]+y
    need(t.equal(out[:,:2],prod[:,:2]),'branch anchors')
    stats['save'].append(((sx.float()-base[:,None]).square().sum(-1),
        (y.float()-y[:,:2].float().repeat(1,16,1)).square().sum(-1),t.stack(factor,1)))
    return out,prod
def post32(t,net,layer,Y,meta,cache,l,deltas,groups,fp):
    att=layer.self_attn;allh=[];vec=[]
    for i,((mask,rot),(k,v,peer)) in enumerate(zip(meta,cache)):
        y=Y[i*8:i*8+8]
        q0,k0,v0=net.qkv(layer,y,tuple(s[:,-1:].float() for s in rot))
        k=k.repeat_interleave(net.G,1).float();v=v.repeat_interleave(net.G,1).float()
        z=q0@k.transpose(-2,-1);z[:,:,:,-1]=(q0*k0).sum(-1)
        z=(z*att.scaling).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
        out=z[:,:,:,:-1]@v[:,:,:-1]+z[:,:,:,-1:]*v0
        H=out.transpose(1,2).reshape(8,32,-1).contiguous()
        if peer is not None:vec.append(engine.pin(t,H,l,peer,att.o_proj.weight))
        allh.append(H)
    if vec:deltas.append(t.cat(vec))
    x=Y+att.o_proj(t.cat(allh))
    return x

def delta(t,x):return x[:,1].float()-x[:,0].float()
def native_steps(t):
    def get(k):
        a=np.load(D/k)
        return t.from_numpy(a).cuda().view(t.bfloat16)
    m=[]
    for l in range(28,34):
        a=get(f'step{l}.npy')
        m.append(delta(t,a[:,1])-delta(t,a[:,0]))
        if l==30:cut=delta(t,a[:,1])
    return get('x.npy'),t.stack(m,1),t.from_numpy(np.load(D/'direct.npy')).cuda().sum(1),cut
def split_batches(t,layer,x,m,d,cut,step,groups,stats):
    chunks=[]
    for j in range(0,N,step):
        sl=slice(j,j+step)
        chunks.append(branch(t,layer,x[sl],m[sl],d[sl],groups,dict(save=stats,cut=cut[sl])))
    return [t.cat(z) for z in zip(*chunks)]
def compute(q):
    t,old,log=gpu_entry(L)
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,testrows(q))
        peerid=t.arange(8,device='cuda')^2;dr=[];ms=[];groups=masks(t,'cuda')
        for l in range(40):
            quota(L);cache=[];post=[]
            if l==28:Y=t.cat([s[:,-1:].repeat(1,32,1) for s in states]).float()
            with net.block(l) as layer:
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<28:continue
                    Q,K,V=net.qkv(layer,raw,rot);att=layer.self_attn
                    peer=None
                    if l in HEAD:
                        peer=t.nn.functional.scaled_dot_product_attention(Q,K,V,attn_mask=mask,scale=att.scaling)[:,:,-1].reshape(8,5120)[peerid].contiguous()
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),peer))
                    if l>=35:
                        for ends in setsN:
                            u=ends[j];h=tr.attend(t,att,mask,*tr.terminal(t,net,layer,u,rot),K,V)
                            ends[j]=tr.step(t,layer,u,h,l,[])
                if l==34:
                    a=[];b0=[]
                    setsN=[list(u.split(8)) for u in split_batches(t,layer,*native_steps(t),8,groups,a)]
                if l>=28:layer.float()
                if 28<=l<=34:
                    x=post32(t,net,layer,Y,meta,cache,l,dr,None,None)
                    if l<34:
                        Y=t.cat([u+layer.mlp(layer.post_attention_layernorm(u)) for u in x.split(80)])
                        ms.append(delta(t,Y)-delta(t,x))
                        if l==30:cut32=delta(t,Y)
                    else:
                        ends32=split_batches(t,layer,x[:,:2],t.stack(ms,1),dr[0]+dr[1],cut32,80,groups,b0)
                        arrays={}
                        for k,li in [('native',a),('tail32',b0)]:
                            for name,values in zip(['source','cells','support'],zip(*li)):
                                arrays[k+'_'+name]=t.cat(values).cpu().numpy()
                        np.savez(L/'dose.npz',**arrays)
                        del Y,ms,dr,cut32
                    del x
                elif l>34:
                    for g in range(2):
                        ends32[g]=engine.replay(t,net,layer,ends32[g],meta,cache,l,[],None,None)
                cache.clear()
                if l%4==0 or l>=26:log('B'+str(l),l+1,41)
        for i,name in enumerate(['source','cells']):
            net.net.model.norm.bfloat16()
            sub=L/name;sub.mkdir();tr.finish(sub,t,net,t.cat(setsN[i]),ends32[i])
        log('done',41,41)
def check():
    ref=np.load(D/'scores.npz');errors={}
    for name,ix,iy in [('source',[0,1,2,3],[0,1,6,7]),('cells',[0,1,2,3,4,5],[0,1,20,21,18,19])]:
        z=np.load(L/name/'scores.npz')
        for mode in ['native','tail32']:
            err=float(abs(z[mode][:,ix,:15]-ref[mode][:,iy,:15]).max())
            need(err<(1e-4 if mode=='tail32' else 1e-12) and np.isfinite(z[mode]).all(),'anchor '+name+mode+str(err))
            errors[name+'_'+mode]=err
    return errors
def inventory():
    return {p.relative_to(L).as_posix():file_sha(p) for p in sorted(L.rglob('*')) if p.is_file() and p.name!='index.json'}
def main():
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['local','check'])
    act=arg.parse_args().action;bind();quota(BASE9);plan=design()
    need(len(SRC)==len(CELLS)==32 and read(D/'index.json')['files']==src.inventory(D) and read(D/'index.json')['plan']==digest(plan9()[0]),'input')
    if act=='local':
        R.mkdir(exist_ok=True);b.host.freeze(R/'offline_plan.json',plan)
        with GpuLease():
            L.mkdir();os.environ.update(AI2050_TEST_WORK_DIR=str(L))
            ix=dict(start=parent.now(),state='failed',plan=digest(plan))
            try:
                _,q,_=plan9();compute(q);ix['anchors']=check();ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(files=inventory(),end=parent.now());save(L/'index.json',ix)
    ix=read(L/'index.json')
    need(ix['files']==inventory() and ix['state']=='completed' and ix['anchors']==check() and digest(plan)==ix['plan']==file_sha(R/'offline_plan.json'),'verify')
    print(parent.now(),ix['anchors'],file_sha(L/'index.json'))
if __name__=='__main__':main()
