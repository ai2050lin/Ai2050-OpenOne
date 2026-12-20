"""Complete local color Jacobian on the 2*128 head coordinates. Batched reverse mode by block."""
from p4494_base import *
import p4494_contrast as margin
import p4494_matrix as failed_gpu
BAD='67e1adb3d2796988fc8a98e54c7a68ec5e6dcb2fd9b809707fe742af35262cef'
ROOT=BASE/'reverse';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='f65fabacc67212f87ff7920c97e582cb2ceebd5cfffaac4957f4725aeb21a38e'
WAYS=['full','noS','no34','noV','noW','no7']
SIX=[9998]+cells.SEL
def prior():
    prior94();checkmod(margin,PAR)
    ix=read(failed_gpu.D/'index.json')
    need(file_sha(failed_gpu.D/'index.json')==BAD and 'resources or duration' in ix['error'] and
         ix['files']==src.inventory(failed_gpu.D),'failed gpu parent')
def design():
    return plan94(__file__,'reverse','两头全部 256 个输入方向至颜色分数的局部映射与接收态交换',
      '同一物名信号的颜色误差排序依赖当前接收态，物种、问法、部位作用可分。',
      '冻结 BF16 原生自然边界，分块反向生成 11 行雅可比，比较不同题的导数作用在完全相同的输入上。',
      'GPU memory guard retry, reuse adjoint storage and release unused allocator cache. New complete 11x256 matrix at each natural receiver, two head writes with adjacent pins. '
      'Require fixed and actual three-direction JVP replay relative <1e-4, block replay <1%, '
      'centered and finite. Predict ten-color preference. Test current J vs development mean J, '
      'development mean metric JtJ by part, and same name form and part of unrelated genus. '
      'Current accuracy>=.75 gain>=.05 lower>0 vs each in both wordings and precisions. '
      'Specificity per factor requires same gain over congener, alias, opposite part or other wording '
      'swap separately. Preserve input vectors exactly. Ablate terminal self V, weight, both, B34 whole MLP '
      'and seven prior units as derivatives. Compare rank hits and vector R of donor-minus-own. '
      'Derivative checks only, not causal ablations. Family 4000 seed4475, known 44 families. GPU 2700s 72MiB.',
      dict(margin=PAR,arms=WAYS,subset=SIX,failed=BAD),['p4494_matrix.py','p4494_margin.py','p4494_contrast.py'],True)
def forward(t,net,old,rows,log):
    states=[];meta=[];cache={};pins={};ends={}
    for j in range(0,len(rows),8):
        x,m,r,_=old.inputs(net,rows[j:j+8])
        states.append(x);meta.append((m,r))
    valid=t.cat([m[:,:,-1:] for m,r in meta])
    angles=tuple(t.cat([r[j][:,-1:] for m,r in meta]).float() for j in range(2))
    for l in range(40):
        with net.block(l) as layer:
            layer.requires_grad_(False)
            pairs=[];kv=[]
            def pin(m,x):
                offset=128*HEAD[l]
                pairs.append(x[0][:,-1,offset:offset+256].contiguous().float())
            if l>=28:ends[l]=t.cat([z[:,-1] for z in states]).float().cpu()
            with ExitStack() as hooks:
                if l in HEAD:hooks.enter_context(layer.self_attn.o_proj.register_forward_pre_hook(pin))
                for j,(m,r) in enumerate(meta):
                    if l>=28:
                        _,k,v=net.qkv(layer,states[j],r)
                        kv.append(t.stack([b0[:,::net.G,:-1] for b0 in (k,v)]))
                    states[j]=old.apply(layer,states[j],m,r)
            if pairs:pins[l]=t.cat(pairs)
            if kv:cache[l]=t.cat(kv,1).cpu()
        if l>=27 or l%4==3:log('natural'+str(l),l+1,53)
    ends[40]=t.cat([z[:,-1] for z in states]).float().cpu()
    return ends,pins,cache,valid,angles
def readgrad(t,net,last):
    # Each position here is a private replica of the same terminal state, one per colour.
    h=last.cuda()[:,None].expand(-1,11,-1).contiguous().requires_grad_()
    g=net.net.model.norm.float()
    g.requires_grad_(False)
    ids=sum(net.hues,[]);w=net.net.lm_head.weight[ids].detach().float()
    z=g(h)@w.T
    v=t.stack([a.logsumexp(-1) for a in z.split(list(map(len,net.hues)),-1)],-1)
    obj=(v-v.mean(-1,keepdim=True)).diagonal(dim1=1,dim2=2).sum()
    return t.autograd.grad(obj,h)[0]
def reverse(t,net,layer,l,ends,valid,angles,kv,pins,bar):
    # All variants share the same forward condition. Detach only the indicated tangent terms.
    a=layer.self_attn;ml=layer.mlp
    nt=len(WAYS);count=11*nt
    pieces=[];ids=[];checks=[]
    for left in range(0,TOTAL,24):
        sl=slice(left,min(left+24,TOTAL))
        x=ends[l][sl].cuda()[:,None].expand(-1,count,-1).contiguous().requires_grad_()
        q,k,v=net.qkv(layer,x,tuple(s[sl] for s in angles))
        k0,v0=[s[sl].cuda().float().repeat_interleave(net.G,1) for s in kv]
        z=t.cat([q@k0.transpose(-2,-1),(q*k).sum(-1,keepdim=True)],-1)
        p=(z*a.scaling).masked_fill(~valid[sl],-t.inf).softmax(-1)
        own=p[:,:,:,-1:]
        def const(z0,keys,dim):
            live=t.tensor([k not in keys for k in WAYS],device='cuda').repeat_interleave(11)
            shape=[1]*z0.ndim;shape[dim]=count
            return t.where(live.reshape(shape),z0,z0.detach())
        # Only the direct product term is frozen, preserving the softmax denominator on other positions.
        y=p[:,:,:,:-1]@v0+const(own,['noS','noW'],2)*const(v,['noS','noV'],2)
        out=y.transpose(1,2).reshape(len(x),count,-1)
        inputs=[x]
        if l in HEAD:
            h=128*HEAD[l]
            pair=pins[l][sl,None].expand(-1,count,-1).contiguous().requires_grad_()
            inputs.append(pair)
            out=t.cat([out[:,:,:h],pair,out[:,:,h+256:]],-1)
        h0=x+a.o_proj(out)
        u=layer.post_attention_layernorm(h0)
        z0=ml.act_fn(ml.gate_proj(u))*ml.up_proj(u)
        if l==34:
            z0=const(z0,['no34'],1)
            mask=t.ones((nt,z0.shape[2]),device='cuda',dtype=t.bool)
            mask[-1,SIX]=False
            z0=t.where(mask.repeat_interleave(11,0)[None],z0,z0.detach())
        h1=h0+ml.down_proj(z0)
        checks.append(h1[:,0].detach().clone())
        grads=t.autograd.grad(h1,inputs,bar[sl].contiguous())
        bar[sl].copy_(grads[0])
        if l in HEAD:ids.append(grads[1][:,:,:128].contiguous())
    err=float((t.cat(checks)-ends[l+1].cuda()).norm()/ends[l+1].norm())
    return bar,t.cat(ids) if ids else None,err
@threadpool_limits.wrap(limits=3)
def run(q,s):
    crosscheck(q);save(D/'source.json',dict(grid=digest(q),prior=PAR))
    t,old,log=runner(D)
    need(min(parent.ram())>=10*2**30,'room for in-memory native KV')
    with t.no_grad():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        ends,pins,cache,valid,angles=forward(t,net,old,q['cases'],log)
    t.cuda.empty_cache()
    bar=readgrad(t,net,ends[40]).repeat(1,len(WAYS),1)
    ids={};errors=[]
    for l in range(39,27,-1):
        with net.block(l) as layer:
            layer.requires_grad_(False)
            bar,pick,err=reverse(t,net,layer.float(),l,ends,valid,angles,cache.pop(l),pins,bar)
            errors.append(err)
            need(err<.01 and t.isfinite(bar).all(),'reverse B'+str(l))
            if l in HEAD:ids[l]=pick
        t.cuda.empty_cache()
        log('reverse'+str(l),80-l,53)
    mats=t.cat([ids[28],ids[30]],2).reshape(TOTAL,len(WAYS),11,256).cpu().numpy()
    d=vectors(q);obj={}
    for i,k in enumerate(WAYS):
        if i<3:np.save(D/(k+'.npy'),np.ascontiguousarray(mats[:,i]))
        obj[k]=applyJ(mats[DEV:,i].astype(float),d)
    np.savez(D/'project.npz',**obj,errors=errors)
    log('done',53,53)
def contexts(q):
    rows=crosscheck(q)
    j=np.arange(N)
    swap=((j//HOLD)*HOLD+(j%HOLD+8)%HOLD)
    need(all(rows[i]['genus']!=rows[s]['genus'] and rows[i]['name']==rows[s]['name'] and
         rows[i]['field']==rows[s]['field'] for i,s in enumerate(swap)),'swap')
    return dict(unrelated=swap,congener=j^2,alias=j^1,part=j^4,wording=sw())
def matrixgap(a,x):
    # mean J^T J computed in the ten-colour contrast space
    A=ten(a.transpose(0,2,1)).transpose(0,2,1)
    out=np.empty(N);u=x[:,1:]-x[:,:1]
    for p in range(2):
        m=np.arange(DEV)//4%2==p
        B=A[m].reshape(-1,256);mat=B.T@B/m.sum()
        ix=np.arange(N)//4%2==p
        d=((u[ix]@mat)*u[ix]).sum(-1)
        out[ix]=d[:,1]-d[:,0]
    return out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=crosscheck(q);f=fam(q);d=vectors(q)
    z=np.load(D/'project.npz');mat=np.load(D/'full.npy').astype(float)
    a=mat[:DEV];J=mat[DEV:]
    errors={'donor':rel(z['full'],natural()),'fixed':rel(applyJ(J,fixed(q)[:,None])[:,0],tr.loadterms()['all']),
            'center':float(np.linalg.norm(mat.sum(1))/np.linalg.norm(mat)),'block':float(z['errors'].max())}
    need(all(v<(.01 if k=='block' else 1e-4) for k,v in errors.items()),'matrix error '+str(errors))
    y={k:ten(z[k]) for k in WAYS}
    for k in WAYS[:3]:
        need(rel(applyJ(np.load(D/(k+'.npy'))[DEV:].astype(float),d),z[k])<1e-6,'contraction')
    for k,ids in contexts(q).items():y[k]=ten(applyJ(J[ids],d))
    y['mean']=ten(d@a.mean(0).T)
    y['meanPart']=ten(applyJ(np.stack([a[np.arange(DEV)//4%2==p].mean(0) for p in range(2)])[np.arange(N)//4%2],d))
    forecasts={k:gap(v) for k,v in y.items()}
    forecasts['metric']=matrixgap(a,d)
    report=dict(errors=errors);summary=[]
    tab=[dict(case=row['case_id'],noun=row['noun'],**{k:float(t0[j]) for k,t0 in forecasts.items()}) for j,row in enumerate(rows)]
    for mode in MODES:
        truth0=ten(truth(mode));lab=gap(truth0)
        votes={k:hit(v,lab) for k,v in forecasts.items()}
        for i,frame in enumerate(FRAMES):
            r=report.setdefault(mode,{})[frame]={}
            sl=rowslice(i)
            def diff(z0):return z0[sl,1:]-z0[sl,:1]
            ref=diff(truth0)
            for k,v in votes.items():
                w=r[k]=dict(acc=aggregate(v[sl],f),gain=aggregate((votes['full']-v)[sl],f))
                if k in y:w['R']=fitstat(ref,diff(y[k]),ref*0,f)['R']
                summary.append(dict(mode=mode,frame=frame,method=k,acc=w['acc'][0],gain=w['gain'][0],
                         lower=w['gain'][1],R=w.get('R',['NA'])[0]))
            ok=lambda k:r[k]['gain'][0]>=.05 and r[k]['gain'][1]>0
            r['main_pass']=r['full']['acc'][0]>=.75 and all(ok(k) for k in ['mean','metric','unrelated'])
            r['specific']={k:ok(k) for k in ['congener','alias','part','wording']}
    return report,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
