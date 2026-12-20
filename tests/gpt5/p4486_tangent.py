"""Pre-intervention terminal JVP for equal-length intra-genus signals."""
import p4486_pair as pair
from p4486_pair import *
ROOT=BASE/'tangent';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='9bf6c86a00afd6412548d068b88c6747a7e01e64362d55fd2037835d951271b5'
DIR=['center','own','alias','residual','rotation','strong','full','false','cut']
J=len(DIR)
def design():
    return init(__file__,'tangent','用原生雅可比预报同属物种信号与错配效应',
      '在不使用受扰答案的条件下，沿原模型局部导数传播可预测异名个体差对颜色和 9998 的作用。',
      '用同一名称类型两种植物的平均项作中心，将异名差投影到中心正交补并配平长度，方向正负成对。',
      'Freeze 170 genera x 8 receivers before new causal run. Fixed donor PN, receiver NP. Natural prefix '
      'unchanged, replace both final head outputs. Compute joint directional derivative with pinned head, '
      'including input-dependent last self KV of every other head. FP32 derivative at each original BF16 '
      'boundary; relative RMS replay error <1%, exact native hs29..40 and previously stored natural terms. '
      'Forecast centered 11 change, 9998 product and clean top two margin. Compare straight W_O through '
      'final norm and zero. Primary new equal-length alias half difference output R>.10 and gain>.05 lower>0 '
      'both same 85 and family-overlap 38. No intervention labels, no calibration. Natural margin is only '
      'used for flip diagnostic. Side diagnostics actual B34/9998, risk, refusal. CUDA 2700s, 1GiB.',
      build(),dict(parent=PAR,dirs=DIR),['p4486_pair.py'],True,boundary='Natural last state B28..39, terminal attention H6/H5, B34/9998, first answer')
def prior():
    pair.prior();b.prior(pair);need(file_sha(pair.D/'index.json')==PAR,'pair')
    prev.source(fresh,[f'main_hs{l:02d}.npy' for l in range(29,41)])
def get_terms(d):
    z=np.load(d/'extra.npy').astype(float)
    return np.concatenate([original(),z],1).astype(float)
def signals(value):
    receiver,source=value
    a=np.arange(N);src=unit(source);m=(src+src[a^2])*.5;u=src-m;v=u[a^1]
    est=np.load(pair.D/'locked.npz')['lexical'].astype(float)[:,:,1].transpose(0,2,1,3,4)
    est=np.stack([est,-est],2).reshape(N,2,128)
    def match(w):
        x=unit(m)
        y=w-(w*x).sum(-1,keepdims=True)*x
        need(mag(y).min()>1e-10,'nondegenerate')
        return unit(y)*mag(u)
    top=np.zeros_like(v);sel=np.argpartition(abs(v),-16,axis=-1)[...,-16:]
    np.put_along_axis(top,sel,np.take_along_axis(v,sel,axis=-1),axis=-1)
    scale=mag(receiver)
    arr=dict(center=scale*m-receiver,own=scale*u,alias=scale*match(v),
        residual=scale*match(v-est[a^1]),rotation=scale*match(np.roll(v,1,-1)),strong=scale*match(top),
        full=scale*src[a^1]-receiver,false=scale*src[a^3]-receiver,cut=-receiver)
    for k in DIR[1:6]:
        x=arr[k];need(np.max(np.abs(mag(x)/mag(arr['own'])-1))<1e-8,'dose')
        for sign in [1,-1]:need(np.max(abs(mag(m*scale+sign*x)/scale-1))<1e-8,'sphere')
    return np.stack([arr[k] for k in DIR])
def getname(t,net,layer,states,meta,reg,h):
    terms=[]
    for j,(raw,(_,rot)) in enumerate(zip(states,meta)):
        ix=slice(8*j,8*j+8)
        q,k,v=net.qkv(layer,raw,rot)
        score=(q[:,h,-1:].float()*k[:,h].float()).sum(-1)*layer.self_attn.scaling
        a=score.masked_fill(reg[ix]==0,-t.inf).softmax(1)
        terms.append(((a*(reg[ix]==2))[:,:,None]*v[:,h].float()).sum(1))
    return t.cat(terms)
def extra_signals(i,allparts):
    # The two heads are matched separately. A copy is used to evaluate the first head before B30 is loaded.
    v=allparts[i]
    tmp=np.stack([v,v],axis=2)
    x=signals(tmp)
    return x[:,:,i]
def colors(t,net,q,target,change):
    ids=sum(q['design']['choices'],[]);pieces=list(map(len,q['design']['choices']))
    weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
    top=t.tensor(baseline(q)[:N,11:13].astype('int64'),device='cuda')
    gap=net.net.lm_head.weight[top[:,0]].float()-net.net.lm_head.weight[top[:,1]].float()
    def output(x):
        y=norm(x);z=(y@weights.T).split(pieces,1);s=t.stack([v.logsumexp(1) for v in z],1)
        return t.cat([s-s.mean(1,keepdim=True),(y*gap).sum(1,keepdim=True)],1)
    return t.stack([t.autograd.functional.jvp(output,target.float(),v)[1] for v in change]).cpu().numpy()
@threadpool_limits.wrap(limits=3)
def run(q,s):
    save(D/'protocol.json',dict(questions=digest(q),baseline=info(q)))
    t,old,log=base.n.runner(D,2700,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'][:N]+q['cases'][N+OLD:];ix0=grid()[0];stored=original()
    with t.no_grad():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices'];need(net.G==5,'group')
        states=[];meta=[]
        for i in range(0,len(rows),8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        valid=t.cat([m[0][:,:,-1:] for m in meta[:N//8]])
        angles=tuple(t.cat([m[1][j][:,-1:] for m in meta[:N//8]]).float() for j in range(2))
        reg=t.tensor(paths.role(rows),device='cuda')
        extra=[];errors=[];allparts={};traj=[]
        dh=t.zeros(J,N,5120,device='cuda');direct=t.zeros_like(dh)
        for l in range(40):
            check_write(D,2**30)
            with net.block(l) as layer:
                layer.requires_grad_(False)
                if l<28:
                    states=[old.apply(layer,y,mask,rot) for y,(mask,rot) in zip(states,meta,strict=True)]
                else:
                    h=t.cat([v[:,-1] for v in states[:N//8]]).float()
                    if l in HEAD:
                        ind=list(HEAD).index(l)
                        term=getname(t,net,layer,states,meta,reg,HEAD[l]).cpu().numpy()
                        need(np.array_equal(term[:OLD],stored[0,:,ind]),'reused natural terms')
                        extra.append(term[OLD:].reshape(2,N-OLD,128))
                        allparts[ind]=np.concatenate((stored[:,:,ind],extra[-1]),1).astype(float)
                        direction=t.from_numpy(extra_signals(ind,allparts)).float().cuda()
                    if l==30:
                        np.save(D/'extra.npy',np.stack(extra,2))
                        states=states[:N//8];meta=meta[:N//8]
                    kv=[]
                    for j,(mask,rot) in enumerate(meta):
                        raw=states[j]
                        if j<N//8:
                            _,k,v=net.qkv(layer,raw,rot);kv.append(t.stack((k[:,::5,:-1],v[:,::5,:-1])))
                        states[j]=old.apply(layer,raw,mask,rot)
                    K,V=t.cat(kv,1).unbind(0);del kv
                    target=t.cat([v[:,-1] for v in states[:N//8]])
                    hs=np.load(fresh.D/f'main_hs{l+1:02d}.npy',mmap_mode='r')
                    need(np.array_equal(old.bits(target),hs[ix0,-1]),'native '+str(l))
                    layer.float();att=layer.self_attn;ml=layer.mlp
                    if l in HEAD:
                        head=HEAD[l];sl=slice(head*128,(head+1)*128)
                        direct+=direction@att.o_proj.weight[:,sl].T
                    errs=[];new=[];unit0=[]
                    for i in range(0,N,40):
                        ix=slice(i,i+40)
                        keys=K[ix].float().repeat_interleave(net.G,1)
                        vals=V[ix].float().repeat_interleave(net.G,1)
                        rot=tuple(v[ix] for v in angles)
                        def fn(x,pin):
                            Q,k,v=net.qkv(layer,x[:,None],rot)
                            a=(Q@t.cat((keys,k),2).transpose(-1,-2))*att.scaling
                            a=a.masked_fill(~valid[ix],-t.inf).softmax(-1)
                            heads=(a@t.cat((vals,v),2)).flatten(1)
                            if l in HEAD:heads=t.cat([heads[:,:sl.start],pin,heads[:,sl.stop:]],1)
                            o=att.o_proj(heads)
                            mid=layer.post_attention_layernorm(x+o)
                            z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                            return x+o+ml.down_proj(z),z[:,9998]
                        pin=t.zeros((40,128),device='cuda')
                        if l in HEAD:
                            if i==0:
                                clean=f64(np.load(fresh.D/f'main_{l}.npz')['head'][ix0,:128])
                                native=t.from_numpy(clean).float().cuda()
                            pin=native[ix]
                        local=[];du=[]
                        for j in range(J):
                            (y,_),(dy,dz)=t.autograd.functional.jvp(fn,(h[ix],pin),
                                (dh[j,ix],direction[j,ix] if l in HEAD else t.zeros_like(pin)))
                            if j==0:errs.append(y-target[ix].float())
                            local.append(dy);du.append(dz)
                        new.append(t.stack(local))
                        if l==34:unit0.append(t.stack(du))
                    if l==34:unitpred=t.cat(unit0,1).cpu().numpy()
                    error=float(t.cat(errs).norm()/target.float().norm());need(error<.01,'replay '+str(l))
                    errors.append(error);dh=t.cat(new,1)
                    traj.append(dh.norm(dim=-1).cpu().numpy())
            if l%2 or l>=28:log('B'+str(l),l+1,41)
        np.savez_compressed(D/'pred.npz',dy=colors(t,net,q,target,dh),linear=colors(t,net,q,target,direct),
            dz=unitpred,errors=np.array(errors),norm=np.stack(traj))
    log('locked',41,41)
def score(q,s,first):
    data=dict(np.load(D/'pred.npz'));z=get_terms(D);a=signals(z)
    need(all(np.isfinite(v).all() for v in data.values()) and data['errors'].max()<.01 and
         data['dy'].shape==(J,N,12) and data['dz'].shape==(J,N),'pred')
    for i in [0,1]:need(np.array_equal(extra_signals(i,{i:z[:,:,i]}),a[:,:,i]),'head')
    return dict(peak=float(data['errors'].max()),locked=file_sha(D/'pred.npz'),extra=file_sha(D/'extra.npy'),
        doses=DIR),[dict(layer=l+28,error=float(v)) for l,v in enumerate(data['errors'])],[]
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
