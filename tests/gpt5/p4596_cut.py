"""Counterfactual activation replay at hs[20]. Names and queries share fixed prefix."""
from p4596_field import *
from p4596_generate import raw
ranks=['full','64','256','1024','2048','random1024','name1024','inputReplay']
def basis(dr,d):
    x=t.as_tensor(np.load(dr/'h20.npy'),device='cuda')
    j=t.as_tensor(np.load(dr/'pos.npz')['role'],device='cuda')
    mu=t.zeros((18,5120),device='cuda')
    for k in j.unique().tolist():mu[k]=x[j==k].mean(0)
    x-=mu[j]
    # Fit only dev. Diagonalization in double to stabilize the low-variance directions.
    gram=(x.T@x).double()
    val,U=t.linalg.eigh((gram+gram.T)*.5)
    pc=U[:,-2048:].flip(1).float().contiguous()
    rng=t.Generator(device='cuda').manual_seed(4596)
    ctrl=t.linalg.qr(t.randn((5120,1024),device='cuda',generator=rng)).Q.contiguous()
    need(max((abs(u.T@u-t.eye(u.size(1),device='cuda'))).amax().item()for u in [pc,ctrl])<1.e-4,'orthogonal')
    np.savez(d/'basis.npz',pc=cpu(pc),mu=cpu(mu),ctrl=cpu(ctrl),spectrum=cpu(val.flip(0)))
    return pc,ctrl,mu
def branches(r,x,pc,ctrl,mu,d):
    c=r.cc;n=sum(z['kind']=='color'for z in c)
    need(n==330 and all(z['kind']=='color' for z in c[:n]),'panel')
    rows=lambda v:t.tensor(v,device='cuda')
    size=4*(len(c)+(len(ranks)-1)*n)
    out=t.empty((size,r.W,5120),device='cuda')
    orig=x[r.valid];mean=mu[r.role[r.valid]]
    centered=orig-mean;coord=centered@pc
    measure=[];end=[];offset=0
    for arm in ranks:
        use=c if arm=='full'else c[:n]
        q=rows([[z['a'],z['a'],z['b'],z['b']]for z in use]).flatten()
        m=rows([[z['a'],z['b'],z['a'],z['b']]for z in use]).flatten()
        end.append(r.end[q])
        state=x.clone()
        if arm!='full':
            if arm=='inputReplay':w=t.as_tensor(np.load(D/'h20pred.npy'),device='cuda')
            elif arm=='random1024':w=mean+(centered@ctrl)@ctrl.T
            else:
                rank=1024 if arm=='name1024'else int(arm)
                w=mean+coord[:,:rank]@pc[:,:rank].T
            state[r.valid]=w
            if arm=='name1024':state[r.I[:,None],r.at]=x[r.I[:,None],r.at]
        delta=(state-x).square().sum(-1)
        base=(x-mu[r.role]).square().sum(-1)
        measure.append(t.stack([t.stack([(v*mask).sum(1)for v in (delta,base)],1)for mask in (r.name,r.valid&~r.name)],1))
        for u in range(0,len(q),48):
            qs,ms=q[u:u+48],m[u:u+48]
            out[offset+u:offset+u+len(qs)]=t.where(r.name[qs,:,None],state[ms],state[qs])
        offset+=len(q)
    need(offset==size,'count')
    np.save(d/'energy.npy',cpu(t.stack(measure)))
    return out,cat(end)
@t.inference_mode()
def validate_run(p,d):
    dr=valid96('dev1')
    r=Model96(p,d,'test');x=r.x
    pc,ctrl,mu=basis(dr,d)
    r.log('dev basis',1,42);t.cuda.empty_cache()
    output={};checkpoints=[]
    for l in range(40):
        if l in stages:r.capture(x,d,l)
        if l==20:
            states,ends=branches(r,x,pc,ctrl,mu,d)
            del pc,ctrl,mu
            t.cuda.empty_cache()
        with r.net.block(l)as L:
            L.float().requires_grad_(False)
            r.step(L,x)
            if l>=20:
                r.step(L,states)
                if l in (25,31,39):
                    idx=t.arange(len(ends),device='cuda')
                    scores=cpu(r.scores(states[idx,ends+6]))
                    need(np.isfinite(scores).all(),'numeric')
                    orig=cpu(r.scores(r.lens(x,r.I)))
                    cnt=len(r.cc);a=scores[:cnt*4].reshape(cnt,4,11)
                    row=np.array([[v['a'],v['b']]for v in r.cc])
                    checked=float(abs(a[:,[0,3]]-orig[row]).max())
                    checkpoints.append(checked)
                    output[f'y{l+1}']=a
                    output[f'cut{l+1}']=scores[cnt*4:].reshape(len(ranks)-1,330,4,11)
                    output[f'nat{l+1}']=orig
        r.log(f'test B{l}',l+2,42)
    np.savez(d/'measure.npz',**output,ranks=ranks,checkpoints=checkpoints)
    print('natural replay',checkpoints,flush=True)
    need(max(checkpoints)<.0005,'self')
    r.log('done',42,42)
if __name__=='__main__':stage96(sys.argv[-1],validate_run)
