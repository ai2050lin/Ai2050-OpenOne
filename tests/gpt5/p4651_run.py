"""P4651. Independent per-example exact low rank B0 updates from real gradients."""
from p4651_panel import L
import p4612_base as old
from p4612_base import *
import ctypes,psutil
C='cuda'
def mem():
    a=(ctypes.c_uint64*8)();a[0]=64;assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(a))
    return [round(x/2**20) for x in (psutil.Process().memory_info().rss,a[2],a[4])]
def cat(xs):return t.cat(xs,0)
def triple(l):
    return [getattr(l.self_attn,k+'_proj') for k in 'qkv']
def gram(u,d):
    return (u@u.mT*d.bmm(d.mT)).sum((1,2)).clamp_min(0).sqrt()
def norm(z):return z.flatten(1).norm(dim=1)
def unit(z):return z/norm(z).clamp_min(1e-20)[:,None,None]
def mul(z,a):return z*a[:,None,None]
def f(y,tgt):
    m=t.nn.functional.one_hot(tgt,11).bool()
    return y[m]-y.masked_fill(m,-t.inf).logsumexp(-1)
def attach(l,u,d,grab):
    hooks=[]
    for module,z in zip(triple(l),d.split([x.out_features for x in triple(l)],-1)):
        def hook(m,args,val,z=z):
            if grab is not None:grab.append((args[0],val))
            return val+(args[0]@u.mT)@z
        hooks.append(module.register_forward_hook(hook))
    return hooks
def block0(l,x,u,d,grab=None):
    hooks=attach(l,u,d,grab)
    if grab is not None:hooks.append(l.post_attention_layernorm.register_forward_pre_hook(lambda m,a:grab.append(a[0])))
    try:return s.block(l,x)
    finally:
        for hook in hooks:hook.remove()
def metrics(l,x,cache,mask,last):
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as r1
    from transformers.models.glm.modeling_glm import apply_rotary_pos_emb as r2
    q,k,v=[a[1] for a in cache[:3]]
    a=l.self_attn
    def split(z):return z.reshape(*z.shape[:2],-1,a.head_dim)
    Q0,K0=split(q),split(k)
    if s.tag=='qwen':Q0,K0=a.q_norm(Q0),a.k_norm(K0)
    qh,kh=(r1 if s.tag=='qwen' else r2)(Q0.transpose(1,2),K0.transpose(1,2),*s.rot)
    kh=kh.repeat_interleave(qh.shape[1]//kh.shape[1],1)
    jj=t.arange(x.shape[1],device=C)
    p=((qh@kh.mT)*a.scaling).masked_fill(jj[None,:]>jj[:,None],-t.inf).softmax(-1)
    selfmass=p.diagonal(dim1=-2,dim2=-1)
    named=(p*mask[:,None,None,:]).sum(-1)
    def pool(h):return (h*mask[:,None]).sum(-1)/mask.sum(-1,keepdim=True)
    att=t.stack([pool(selfmass),pool(named-selfmass),named[t.arange(len(x)),:,last]],1)
    return [s.pool(z,mask) for z in (x,cache[0][0],q,k,v)]+[att]
def bg(c,id0,model,lo,hi,probe=False):
    # model = expression for a batch of virtual weights at which gradients are taken
    x,last,mask,mp,tgt=c
    e,u,d=model
    x=x[id0]+mp[id0]@e
    bank=[]
    def log(k,stage):s.log(k,int(lo+(hi-lo)*stage/81))
    with t.no_grad():
        for j in range(40):
            bank.append(x.clone() if j<21 else x.cpu())
            if not j:
                with s.layers(0)as (l,):
                    for i in range(0,len(x),16):
                        h=slice(i,i+16);x[h]=block0(l,x[h],u[h],d[h])
            else:s.fwd(x,j,20)
            if j%8==0:log('grad fwd B'+str(j),j+1)
    y=s.score(x.requires_grad_(),last[id0])
    g=t.autograd.grad(f(y,tgt[id0]).sum(),x)[0]
    y=y.detach();del x
    rows=[];err=0
    for j in reversed(range(40)):
        a=bank.pop().cuda()
        with s.layers(j)as (l,):
            for i in range(0,len(a),12):
                h=slice(i,i+12);v=a[h].detach().requires_grad_()
                if j:
                    g[h]=t.autograd.grad(s.block(l,v),v,g[h])[0]
                    continue
                cache=[]
                val=block0(l,v,u[h],d[h],cache)
                z=[k[1] for k in cache[:3]]
                gx,gr,*ds=t.autograd.grad(val,[v,cache[3],*z],g[h],retain_graph=True)
                pieces=[gr]+[t.autograd.grad(r,v,b,retain_graph=True)[0] for r,b in zip(z,ds)]
                with t.no_grad():
                    # q,k,v captured before delta. At step 2 direct paths through delta also belong to projection.
                    extra=(t.cat(ds,-1)@d[h].mT)@u[h]
                if probe:
                    assert not extra.any()
                else:
                    for r,b in enumerate(ds):
                        dz=d[h].split([k.shape[-1] for k in ds],-1)[r]
                        pieces[r+1]+=t.autograd.grad(cache[0][0],v,(b@dz.mT)@u[h],retain_graph=True)[0]
                with t.no_grad():
                    err=max(err,float((norm(gx-sum(pieces))/norm(gx)).max()))
                    mat=mp[id0[h]].mT
                    Z=t.stack([mat@p for p in pieces],1)
                    row=[Z,cache[0][0].detach(),t.cat(ds,-1)]
                    if probe:row+=metrics(l,v,cache,mask[id0[h]],last[id0[h]])
                    rows.append(row)
                del val,cache,z,pieces
        if j%8==0:log('grad back B'+str(j),80-j)
    assert err<1e-4,err
    s.log('gradient relmax '+str(err),hi)
    return y,err,[cat(k) for k in zip(*rows)]
@t.no_grad()
def runeval(c,models,lo,hi,allroles=True):
    x,last,mask,mp,tgt=c
    n=len(x)//6;items=list(models)
    r=6 if allroles else 1
    rows=t.arange(n,device=C)[:,None]*6+t.arange(r,device=C)
    def take(mat,i):return mat[i].repeat_interleave(r,0)
    outputs=[]
    # Avoid large replications of QKV factors
    for start in range(0,len(items),max(1,2400//(n*r))):
        group=items[start:start+max(1,2400//(n*r))]
        y=t.empty(len(group)*n*r,*x.shape[1:],device=C)
        with s.layers(0)as (l,):
            for j,key in enumerate(group):
                e,u,d=models[key]
                for i in range(0,n,24//r):
                    h=slice(i,min(n,i+24//r));idx=rows[h].flatten()
                    xx=x[idx]+mp[idx]@take(e,h)
                    z=block0(l,xx,take(u,h),take(d,h))
                    off=(j*n+i)*r;y[off:off+len(z)]=z
        for k in range(1,40):
            s.fwd(y,k,32)
            if k%6==1 or k==39:s.log('evaluate '+str(start)+' B'+str(k),int(lo+(hi-lo)*(start+len(group)*(k+1)/40)/len(items)))
        outputs.append(s.score(y,last[rows.flatten()].repeat(len(group))).reshape(len(group),n,r,11).cpu().numpy())
        del y
    return np.concatenate(outputs)
def experiment(a,prefix,lo,hi):
    step=lambda p:round(lo+(hi-lo)*p/100)
    n=len(a)
    rr=[r for v in a for r in v['rows']]
    x,last=old.inputs([r['ids']for r in rr])
    m=s.span(rr)
    target=t.tensor([v['target'] for v in a],device=C)
    ids=[list(dict.fromkeys(r['ids'][r['start']:r['end']])) for r in rr[::6]]
    k=max(map(len,ids))
    tok=t.tensor([v+[-1]*(k-len(v))for v in ids],device=C)
    im=t.tensor([r['ids']+[-2]*(s.W-len(r['ids']))for r in rr],device=C)
    mp=(im[:,:,None]==tok.repeat_interleave(6,0)[:,None,:]).float()
    c=x,last,m,mp,target.repeat_interleave(6)
    idx=t.arange(n,device=C)*6
    with s.layers(0)as (l,):D=sum(i.out_features for i in triple(l))
    empty=lambda b:[t.zeros(b,k,s.H,device=C),t.zeros(b,1,s.H,device=C),t.zeros(b,1,D,device=C)]
    e0,u0,d0=empty(n)
    which=t.tensor([0,1,2,3],device=C)
    y,er,part=bg(c,(idx[:,None]+which).flatten(),empty(4*n),lo,step(20),True)
    z,u,d,*features=[v.reshape(n,4,*v.shape[1:])for v in part]
    del part
    E=z[:,0].sum(1);U=u[:,0];D0=d[:,0]
    gain=lambda v:t.minimum(2/v.clamp_min(1e-12),t.full_like(v,.06))
    def delta(e,u,d):
        ge=norm(e);gw=gram(u,d)
        return mul(unit(e),gain(ge)),mul(d,t.minimum(2/gw.clamp_min(1e-12),t.full_like(gw,.30))/gw.clamp_min(1e-12))
    e1,d1=delta(E,U,D0)
    # Validate a materialized single full QKV delta on a second input.
    actual=d1[0].T@U[0];v=u[0,1]
    err=float(((v@actual.T)-(v@U[0].mT)@d1[0]).norm()/(v@actual.T).norm())
    assert err<1e-4
    del actual
    gramZ=z.flatten(3).double()
    gramZ=gramZ.flatten(1,2)@gramZ.flatten(1,2).mT
    G=t.einsum('bith,bjsh->bijts',u,u)
    GG=(G*t.einsum('bith,bjsh->bijts',d,d)).sum((-2,-1))
    del G
    def arr(t0):return t0.detach().cpu().numpy()
    # all dense coordinates kept for pooled features, and per-row gradients
    np.savez(s.out/(prefix+'grad.npz'),z=arr(z),gram=arr(gramZ),wgram=arr(GG),ids=arr(tok),pos=arr(im.reshape(n,6,-1)),y=arr(y.reshape(n,4,11)),err=[er,err],
             **{key:arr(val) for key,val in zip(['emb','norm','q','k','v','attention'],features)})
    del features,gramZ
    init=dict(base=(e0,u0,d0),E1=(e1,u0,d0),W1=(e0,U,d1),J1=(e1,U,d1))
    for p in [1,-1]:init['fd'+str(p)]=(p*.01*e1,U,p*.01*d1)
    pre=runeval(c,init,step(20),step(27),False)
    q=t.tensor(pre[:,:,0],device=C)
    slopes=(f(q[4],target)-f(q[5],target))/.02
    expect=(e1*E).sum((1,2))+gram(U,D0)*gram(U,d1)
    rel=abs(slopes/expect-1)
    base_err=float((q[0]-y.reshape(n,4,11)[:,0]).abs().max())
    assert base_err<.002 and rel.median()<.05,(base_err,rel.median())
    s.log('FD median %.6f max %.6f'%(rel.median(),rel.max()),step(27))
    # second step on independently learned embedding, projections and both
    b=[cat([e1,e0,e1]),U.repeat(3,1,1),cat([t.zeros_like(d1),d1,d1])]
    train,er2,part=bg(c,idx.repeat(3),b,step(27),step(43))
    assert float((train-q[1:4].flatten(0,1)).abs().max())<.002
    Z2,U2,D2=part
    e2,d2=delta(Z2.sum(1),U2,D2)
    es=e1+e2[:n];ej=e1+e2[n*2:]
    us=t.cat([U,U2[n:2*n]],1);ds=t.cat([d1,d2[n:2*n]],1)
    uj=t.cat([U,U2[2*n:]],1);dj=t.cat([d1,d2[2*n:]],1)
    del part,b
    data={k:v for k,v in list(init.items())[:4]}
    def branch(name,parts):
        val=z[:,0,parts].sum(1)
        data[name]=(mul(unit(val),norm(e1)),u0,d0)
    for name,ix in zip(['noQ','noK','noV','noQK','res'],[[0,2,3],[0,1,3],[0,1,2],[0,3],[0]]):branch(name,ix)
    rand=t.randn_like(e1)*(tok>=0)[:,:,None]
    data.update(random=(mul(unit(rand),norm(e1)),u0,d0),Es=(es,u0,d0),Ws=(e0,us,ds),ind=(es,us,ds),
                Ej=(ej,u0,d0),Wj=(e0,uj,dj),joint=(ej,uj,dj),halfE=(ej/2,u0,d0),halfW=(e0,uj,dj/2),halfJ=(ej/2,uj,dj/2))
    total=lambda e,u,d:(norm(e)**2+gram(u,d)**2).sqrt()
    budget=t.minimum(t.minimum(norm(es),gram(us,ds)),total(ej,uj,dj))
    data.update(eqE=(mul(unit(es),budget),u0,d0),eqW=(e0,us,mul(ds,budget/gram(us,ds))),
                eqJ=(mul(ej,budget/total(ej,uj,dj)),uj,mul(dj,budget/total(ej,uj,dj))))
    data['eqInd']=(mul(es,budget/total(es,us,ds)),us,mul(ds,budget/total(es,us,ds)))
    norms=t.stack([t.stack([norm(e),gram(u,d),total(e,u,d)],1) for e,u,d in data.values()])
    assert (norms[-4:,:,2]-budget).abs().max()<1e-5
    np.savez(s.out/(prefix+'steps.npz'),norms=arr(norms),pre=pre,fd=arr(slopes),expected=arr(expect),err=[base_err,er2],names=list(data),targets=arr(target),
             e1=arr(e1),es=arr(es),ej=arr(ej),uj=arr(uj),dj=arr(dj),us=arr(us),ds=arr(ds))
    del Z2,U2,D2,u,d,z
    scores=runeval(c,data,step(43),step(99))
    assert np.isfinite(scores).all() and abs(scores[0,:,:4]-arr(y.reshape(n,4,11))).max()<.002
    back=runeval(c,dict(base=(e0,u0,d0)),step(99),hi,False)
    assert abs(back-pre[:1]).max()<.002
    np.savez(s.out/(prefix+'scores.npz'),scores=scores,restore=back)
def run():
    s.init_scores()
    a=read(L/(s.tag+'.json'))
    write(s.out/'run.json',dict(scripts={f.name:sha(f)for f in Path(__file__).parent.glob('p4651*.py')},mem=mem(),mode='BF16 to FP32 streamed',time=time.strftime('%F %T')))
    if len(sys.argv)>3:experiment(a[:2],'pilot',0,99)
    else:
        experiment(a[:64],'plant',0,68)
        t.cuda.empty_cache()
        experiment(a[64:],'part',68,99)
if __name__=='__main__':
    old.B=L
    for k,h in read(L/'seal.json').items():
        if 'model-'not in k:assert sha(ROOT/k)==h,k
    log=s.log
    def monitor(msg,pct):
        log(msg+' rss/free/commit='+str(mem()),pct)
    s.log=monitor
    old.start(run)
