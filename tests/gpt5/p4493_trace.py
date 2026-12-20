"""P4493 analytic first-order predictions along natural Qwen3 states, no trial output used for selection."""
from p4493_base import *
import p4493_predict as pred
ROOT=BASE/'trace';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='36c3797ad111cbce0a04ff88e7a71e57d371d3eb196c8b296c8dc851dad76190'
CAND=['colour','energy','active','random']
POS=['onlyN','noS','noPre','noPost','noP','noPrev','noV','noW','spin']
DIR=['all']+POS+['remaining','single']+CAND+['rollZ']
ix=DIR.index
K=64;J=len(DIR)
def prior():prior93();checkmod(pred,PAR)
def design():
    return plan93(__file__,'trace','自然状态的全层局部导数能否预报 B34 及非物名位置的颜色响应',
       '按真实原生参数链传播的导数能预报固定物名干预下的 B34 其余作用和非物名注意力作用。',
       '两头的开发平均物名改变量沿 B28–39 末位的局部导数传播。开发属确定 64 单元，预报候选及位置干预。',
       'No training. Natural BF16 boundaries, FP32 analytical RMSNorm, attention, product and output derivatives. '
       'First 8 rows per block checked vs independent autograd JVP, relative RMS <.001, native block replay '
       '<.01, exact selected product parity at B34. Positive D, pinned heads and neighbors. Target '
       'y(b34)-y(unit) or y(onlyN)-y(full) from P4492, 10 colors centered. R>.10 gain>=.05 '
       'lower>0 vs D-X34 and separate squares, record, part and paired interaction in both forms per precision. '
       'Qualify mechanism intervention on passing precision only, report BF16 separately. '
       'Developer 376 RMS(dz) times norm of down column projected to ten mean unembedding directions '
       'times final norm weight, exclude 9998. K64, controls tangent norm, natural strength and random. '
       'Predict per-arm change from full in advance. N=literal noun, P=part, pre=other prefix before part, '
       'post=after cue except terminal. Save complete BF16 dz34, compact derivatives. Same exposures, '
       '4000 family samples seed4475. CUDA 2700s disk 72 MiB.',
       dict(k=K,arms=DIR,parent=PAR),['p4493_predict.py'],True)
def regions(rows):
    out=np.zeros((len(rows),6,64),dtype=bool)
    for j,r in enumerate(rows):
        ids=r['ids'];p=r['spans']['P'];n=r['spans']['N']
        need(max(n)<min(p)<=max(p)<len(ids)-2,'layout')
        for t0 in range(len(ids)):
            c=0 if t0 in n else 1 if t0 in p else 2 if t0<min(p) else 4 if t0==len(ids)-1 else 3
            out[j,c,t0-len(ids)]=True
        out[j,5,-2]=True
    need(out[:,:5].sum(1).max()==1 and out[:,3,-2].all(),'roles')
    return out
def fixedall(q):
    allD=np.load(joint.D/'pred.npz')['full_flat']
    d=.5*(allD+allD[np.arange(TOTAL)^4])
    x=fixed(q);need(np.array_equal(d[DEV:].astype('f'),x),'direct')
    return d.astype('f')
def norm(t,n,x,dx):
    # Normalize x and differentiate along every dx. Only the last dimension is normalized.
    v=(x*x).mean(-1,keepdim=True)+n.variance_epsilon
    s=n.weight*v.rsqrt()
    return x*s,(dx-x*((x*dx).mean(-1,keepdim=True)/v))*s
def qkv(t,net,layer,x,dx,angles):
    a=layer.self_attn
    u,du=norm(t,layer.input_layernorm,x,dx)
    def proj(mod,v):return mod(v).reshape(v.shape[0],v.shape[1],-1,128).transpose(1,2)
    q,dq=norm(t,a.q_norm,proj(a.q_proj,u),proj(a.q_proj,du))
    k,dk=norm(t,a.k_norm,proj(a.k_proj,u),proj(a.k_proj,du))
    q,k=net.rotate(q,k,*angles);dq,dk=net.rotate(dq,dk,*angles)
    rep=lambda x:x.repeat_interleave(net.G,1)
    return q,rep(k),rep(proj(a.v_proj,u)),dq,rep(dk),rep(proj(a.v_proj,du))
def top(scores):
    return np.stack([np.argsort(-a,kind='stable')[:K] for a in scores])
def select(t,net,ml,dz,gold):
    z=dz.float()
    weights=net.net.lm_head.weight
    C=t.stack([weights[ids].float().mean(0) for i,ids in enumerate(net.hues) if i!=9])
    C=(C-C.mean(0))*net.net.model.norm.weight.float()
    W=ml.down_proj.weight
    M=C@W
    strength=z.square().mean(0).sqrt()
    U=np.load(field.D/'unit34.npz')
    raw=np.stack([(M.norm(dim=0)*strength).cpu().numpy(),(W.norm(dim=0)*strength).cpu().numpy(),
                 U['scores'][1],np.random.default_rng(4493).random(len(strength))]).astype(float)
    raw[:,9998]=-1
    sel=top(raw)
    need(9998 not in sel,'excluded')
    np.savez(D/'ranking.npz',ids=sel,score=raw,C=M.cpu().numpy(),rms=strength.cpu().numpy())
    return t.tensor(sel,device='cuda')
def local(t,net,layer,x,dx,angles,mask,prefix,pin,d,l,reg,check):
    a=layer.self_attn;ml=layer.mlp
    k0,v0=[z.float().repeat_interleave(net.G,1) for z in prefix]
    q,k,v,dq,dk,dv=qkv(t,net,layer,x,dx,angles)
    keys=t.cat([k0,k],2);values=t.cat([v0,v],2)
    prob=((q@keys.transpose(-2,-1))*a.scaling).masked_fill(~mask,-t.inf).softmax(-1)
    dp=dq@keys.transpose(-2,-1)
    dp[:,:,:,-1]+=(q*dk).sum(-1)
    dw=prob*(dp-(dp*prob).sum(-1,keepdim=True))*a.scaling
    o=(prob@values).transpose(1,2).flatten(2)
    lastV=prob[:,:,:,-1:]*dv;lastW=dw[:,:,:,-1:]*v
    do=dw@values+lastV
    orig=do[:,:,:1].clone()
    for key,j in [('onlyN',0),('noPre',2),('noPost',3),('noP',1),('noPrev',5)]:
        m=ix(key)
        part=(dw[:,:,m:m+1]*reg[:,None,j:j+1])@values
        if key=='onlyN':do[:,:,m:m+1]=part
        else:do[:,:,m:m+1]-=part
    for key,part in [('noS',lastW+lastV),('noV',lastV),('noW',lastW),('spin',(lastW+lastV).roll(1,-1))]:
        j=ix(key);do[:,:,j]-=part[:,:,j]
    do=do.transpose(1,2).flatten(2)
    if l in HEAD:
        left=128*HEAD[l]
        o[:,:,left:left+256]=pin
        do[:,:,left:left+128]=d
        do[:,:,left+128:left+256]=0
    y=x+a.o_proj(o);dy=dx+a.o_proj(do)
    u,du=norm(t,layer.post_attention_layernorm,y,dy)
    g=ml.gate_proj(u);sig=g.sigmoid();b0=ml.up_proj(u)
    dz=sig*(1+g*(1-sig))*b0*ml.gate_proj(du)+g*sig*ml.up_proj(du)
    h=y+ml.down_proj(ml.act_fn(g)*b0)
    if check:
        def fn(x0,pp):
            q1,k1,v1=net.qkv(layer,x0,angles)
            w=(q1@t.cat([k0,k1],2).transpose(-2,-1)*a.scaling).masked_fill(~mask,-t.inf).softmax(-1)
            out=(w@t.cat([v0,v1],2)).transpose(1,2).flatten(2)
            if l in HEAD:out=t.cat([out[:,:,:left],pp,out[:,:,left+256:]],2)
            yy=x0+a.o_proj(out)
            return yy+ml(layer.post_attention_layernorm(yy))
        pp=t.zeros((len(x),1,256),device='cuda') if pin is None else pin
        delta=t.zeros_like(pp)
        if l in HEAD:delta[:,:,:128]=d
        _,dv0=t.autograd.functional.jvp(fn,(x,pp),(dx[:,:1],delta))
        err=float((dv0-dy[:,:1]-ml.down_proj(dz[:,:1])).norm()/dv0.norm().clamp_min(1e-12))
    else:err=None
    return h,dy,dz,err
def readout(t,net,x,dx):
    ids=sum(net.hues,[]);lens=list(map(len,net.hues))
    W=net.net.lm_head.weight[ids].float()
    y,dy=norm(t,net.net.model.norm,x,dx)
    z=(y@W.T).split(lens,-1);dz=(dy@W.T).split(lens,-1)
    out=t.stack([(a.softmax(-1)*v).sum(-1) for a,v in zip(z,dz)],-1)
    return (out-out.mean(-1,keepdim=True)).cpu().numpy()
@threadpool_limits.wrap(limits=3)
def run(q,s):
    cases92(q);rows=q['cases'];wrt=fixedall(q)
    r=regions(rows);save(D/'source.json',dict(grid=digest(q),parent=PAR))
    t,old,log=runner(D)
    with t.no_grad():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        reg=t.tensor(r,device='cuda')
        states=[];meta=[]
        for i in range(0,TOTAL,8):
            h,mask,rot,pos=old.inputs(net,rows[i:i+8])
            states.append(h);meta.append((mask,rot))
        valid=t.cat([m[0][:,:,-1:] for m in meta])
        angles=tuple(t.cat([m[1][j][:,-1:] for m in meta]).float() for j in range(2))
        dx=t.zeros((TOTAL,J,5120),device='cuda')
        errors=[];jvp=[];powers=[];rawdir=None
        for l in range(40):
            disk(D)
            with net.block(l) as layer:
                layer.requires_grad_(False)
                if l<28:
                    for j,(mask,rot) in enumerate(meta):states[j]=old.apply(layer,states[j],mask,rot)
                    if l%4==3:log('natural'+str(l),l+1,41)
                    continue
                ml=layer.mlp;x=t.cat([a[:,-1:] for a in states]).float();kv=[];pin=[];actual=[]
                def hp(m,inp):
                    a=HEAD[l]*128
                    pin.append(inp[0][:,-1:,a:a+256].float().clone())
                def u34(m,inp):actual.append(inp[0][:,-1,9998].clone())
                with ExitStack() as stack:
                    if l in HEAD:stack.enter_context(layer.self_attn.o_proj.register_forward_pre_hook(hp))
                    if l==34:stack.enter_context(ml.down_proj.register_forward_pre_hook(u34))
                    for j,(mask,rot) in enumerate(meta):
                        _,k0,v0=net.qkv(layer,states[j],rot)
                        kv.append(t.stack((k0[:,::net.G,:-1],v0[:,::net.G,:-1])))
                        states[j]=old.apply(layer,states[j],mask,rot)
                kv=t.cat(kv,1)
                target=t.cat([v[:,-1:] for v in states]).float()
                if l==34:
                    prev=np.load(field.D/'unit34.npz')
                    need(np.array_equal(old.bits(t.cat(actual)),prev['z'][:,np.searchsorted(prev['ix'],9998)]),'unit')
                if l in HEAD:
                    pin=t.cat(pin)
                    d=t.tensor(np.split(wrt,2,axis=1)[int(l==30)],device='cuda')[:,None]
                layer.float()
                recompute=[];new=[];gold=[];scores=[]
                for start,stop in [(0,DEV),(DEV,TOTAL)]:
                    for j in range(start,stop,32):
                        sl=slice(j,min(j+32,stop))
                        h,dy,dz,err=local(t,net,layer,x[sl],dx[sl],tuple(a[sl] for a in angles),valid[sl],
                               kv[:,sl],pin[sl] if l in HEAD else None,d[sl] if l in HEAD else None,l,
                               reg[sl],j==0)
                        if j==0:jvp.append(err)
                        recompute.append(h)
                        if l==34:
                            scores.append(dz[:,0].bfloat16().clone())
                            if not start:gold.append(dz[:,0].clone())
                            else:
                                a=dz[:,0].clone();a[:,9998]=0
                                dy[:,ix('remaining'):]=0
                                dz[:,ix('remaining'):]=0
                                dz[:,ix('remaining')]=a
                                dz[:,ix('single'),9998]=dz[:,0,9998]
                                for i,k in enumerate(CAND):dz[:,ix(k),sel[i]]=a[:,sel[i]]
                                dz[:,ix('rollZ')]=a.roll(1,-1)
                        new.append(dy+ml.down_proj(dz))
                    if l==34 and not start:sel=select(t,net,ml,t.cat(gold),None)
                if l==34:
                    np.save(D/'dz.npy',old.bits(t.cat(scores)))
                    rawdir=t.cat(new)[DEV:,ix('remaining'):ix('remaining')+1].clone()
                err=float((t.cat(recompute)-target).norm()/target.norm())
                errors.append(err)
                need(err<.01 and jvp[-1]<.001,'B%d relative %g JVP %g'%(l,err,jvp[-1]))
                dx=t.cat(new)
                powers.append(dx[DEV:].norm(dim=-1).cpu().numpy())
                del kv,new
            log('B'+str(l),l+1,41)
        p=readout(t,net,target[DEV:],dx[DEV:]);direct=readout(t,net,target[DEV:],rawdir)[:,0]
        np.savez(D/'locked.npz',errors=errors,jvp=jvp,powers=np.stack(powers),p=p,direct=direct)
        log('done',41,41)
def loadterms():
    v=np.load(D/'locked.npz')
    p={k:v['p'][:,j].astype(float) for j,k in enumerate(DIR)}
    p['nonname']=p['all']-p['onlyN'];p['direct']=v['direct'].astype(float)
    return p
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    cases92(q);f=fam(q);v=np.load(D/'locked.npz');p=loadterms()
    need(v['errors'].max()<.01 and v['jvp'].max()<.001 and np.isfinite(v['p']).all(),'JVP')
    data=np.load(D/'ranking.npz');ids=data['ids']
    need(np.array_equal(ids,top(data['score'])) and 9998 not in ids,'rank')
    rep=dict(maxReplay=float(v['errors'].max()),maxJVP=float(v['jvp'].max()),
             overlap=(np.isin(ids,ids[0]).sum(1)).tolist())
    tab=[dict(method=k,rank=j+1,unit=int(u),value=float(data['score'][i,u]))
           for i,k in enumerate(CAND) for j,u in enumerate(ids[i])]
    summary=[];a=np.load(pred.D/'fit.npz')
    for k in ['remaining','nonname']:
        for mode in MODES:
            y=prior_y(mode,k)
            for i,name in enumerate(FRAMES):
                sl=rowslice(i);ref=y[sl]
                r=rep.setdefault(k,{}).setdefault(mode,{}).setdefault(name,{})
                for ctl in ['x34','self2']:
                    r[ctl]=compare(ref,p[k][sl],a[ctl][sl,pred.sl(k,mode)],f)
                r['passed']=all(allgood(r[v0]) for v0 in ['x34','self2'])
                for method in ([k,'direct','rollZ']+CAND if k=='remaining' else [k]):
                    z=compare(ref,p[method][sl],ref*0,f)
                    r[method]=z
                    summary.append(dict(target=k,mode=mode,frame=name,method=method,**{t:v0['R'][0] for t,v0 in z.items()}))
    return rep,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
