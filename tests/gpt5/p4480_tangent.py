"""Predict withheld partial value removals using local terminal Jacobians on the natural trajectory."""
import p4479_causal as flow
from p4479_causal import (gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE as LAST,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,Tokenizer,mat,nat,
    make,dataset,HEAD,base,center)
BASE=LAST.parent/'p4480'
ROOT=BASE/'tangent';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='f0cc4be1ec895f6224fe1a851ca3feeff271c3ec4d1bcaaa5fa25c0a853fd7b6'
EXTRA=pred.EXTRA+['p4479_predict.py','p4479_cuda.py','p4479_causal.py']
TAGS=['end','early']
METHODS=['dynamic','weight','natural','random']
RULE=('Qwen3-14B held perturbations of exposed P4478 inputs only. On final query mask either final noun subtoken '
 'or remaining name tokens, V only in B28/H6 and B30/H5, no renormalization, primary end excluding one-token names. '
 'Before intervention, local FP32 Jacobian-vector products reset at each natural BF16 boundary, fixed preceding KV, '
 'self KV differentiable. Through B34 predict normalized x, g,u and nonlinear z, supplied-name rival and centered '
 '11 first-color log scores via B39. Compare frozen direct VO into B34 with no intermediate response and zero color '
 'change. Signed contributions of attention and MLP measured in common B34 natural normalization tangent. Require '
 'natural residual replay bitwise 29-40 and relative RMS FP32 mismatch <.01 per block. Rank by |pred dx*w_up|, '
 'compare |w_up|, |x*w_up| and shared shuffled order seed4480. Freeze 32/128. R=1-SSE/sum(actual change^2); '
 'R>.1 and gain>=.05 with positive 95% family lower over direct for u,z and zero for color. Wrong rival hits gain '
 '>=.10 vs previous runner-up with family lower>0 on >=20 losses. 4000 family samples seed4475. No weight edit. '
 'GPU 12 GiB free, RAM9GiB, disk 1 GiB time 2700s.')
def study(entry,tag,title,hyp,method,rules,s,extra=()):
    q=dataset(sent);gpu.alignment(q['cases'])
    plan,_,s=make(entry,tag,title,hyp,method,rules,q,s,EXTRA+list(extra),True,list(range(28,41)),
        'Answer. Active head values, terminal writes, B34 pre-MLP x and 9998 g,u,z, first 11 color readouts.')
    key='p4480-'+tag
    plan['dataset'].update(id=key,exposure='Old P4478 templates, labels and P4479 joint mask outcomes known. New subspan mask only.')
    plan['acquisition']['capture']['readouts']=['answer']
    plan['analysis']['method_version']=key+'-v1'
    plan['objective']='检验物名局部读入的变化能否提前预测到第 9998 单元及颜色，并在单元内定点恢复。'
    validate_plan(plan);return plan,q,s
def design():
    return study(__file__,'tangent','P4480 逐层预报物名不同片段如何影响第 9998 单元及颜色',
       '沿自然状态求导比只把物名写入加到第 34 块更能预报单元变化。',
       '分开词尾与其余物名的双头值，按原生边界逐层传播导数，提前排序上投影输入。',RULE,
       dict(seed=4440,audit=REF,controls=METHODS,segments=TAGS))
def prior():
    need(file_sha(LAST/'verification_all.json')==REF,'previous')
    for m in [paths,sent,ctl,pred,flow]:b.prior(m)
def masks(rows):
    reg=paths.role(rows)
    end=np.zeros_like(reg,dtype=bool)
    for i,u in enumerate(rows):end[i,64-len(u['ids'])+max(u['spans']['N'])]=1
    need(np.all((reg==2)[end]) and not np.any(end[:,-1]),'end')
    return np.stack([end,(reg==2)&~end])
def direct(q):
    w,eps=pred.weights(q);res=f64(np.load(sent.D/'main_B34.npz')['post'])
    pieces=[];sel=masks(q['cases'])
    for l in HEAD:
        a,v,reg=paths.source(l)
        h=-((a[None,:,:1]*sel[:,:,None])@v)[:,:,0]
        o=f64(np.load(paths.D/f'qkv{l}.npz')['o'])[:,:128]
        pieces.append(h@o.T)
    return np.stack(pieces),res,w,eps
def baseline(pieces,res,w,eps):
    return np.stack([pred.project(res+x,w,eps)-pred.project(res,w,eps) for x in pieces.sum(0)])
def tangent_read(dx,res,w,eps,rows):
    den=(res**2).mean(1,keepdims=True)+eps
    unit=(w[:,None]*rows)[None,:,:]/np.sqrt(den[:,:,None])
    dual=unit-res[:,:,None]*((res[:,:,None]*unit).mean(1)/den)[:,None,:]
    return np.einsum('...bi,bik->...bk',dx,dual)
def ranks(x,dx,wu):
    top=lambda y:np.argsort(-np.abs(y),axis=-1,kind='stable')[...,:128]
    const=lambda u:np.broadcast_to(u,(*dx.shape[:-1],128))
    return np.stack([top(dx*wu),const(top(wu)),const(top(x*wu)),const(np.random.default_rng(4480).permutation(5120)[:128])],2).astype('int16')
def forecast(q,x,dx):
    return np.stack([np.column_stack([pred.zread(x+v)-pred.zread(x),pred.identify(q,x+v)]) for v in dx])
@threadpool_limits.wrap(limits=3)
def run(q,s):
    t,old,log=base.n.runner(D,2700,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];N=len(rows);save(D/'questions.json',q)
    with t.no_grad():
        net=old.Stream(q['snapshot']);need(net.G==5,'GQA')
        pref=np.load(paths.D/'prefix.npy',mmap_mode='r')
        states=[t.from_numpy(pref[i:i+8].copy()).view(t.bfloat16).cuda() for i in range(0,N,8)]
        del pref
        meta=[old.inputs(net,rows[i:i+8])[1:3] for i in range(0,N,8)]
        valid=t.cat([m[0][:,:,-1:] for m in meta])
        angles=tuple(t.cat([m[1][j][:,-1:] for m in meta]).float() for j in range(2))
        sel=t.from_numpy(masks(rows)).cuda()
        dh=t.zeros(2,N,5120,device='cuda')
        increments=[];errors=[]
        for l in range(28,40):
            h=t.cat([v[:,-1] for v in states]).float()
            with net.block(l) as layer:
                layer.requires_grad_(False)
                kv=[]
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j]
                    _,k,v=net.qkv(layer,raw,rot)
                    kv.append(t.stack((k[:,::5,:-1],v[:,::5,:-1])))
                    states[j]=old.apply(layer,raw,mask,rot)
                K,V=t.cat(kv,1).unbind(0);del kv
                target=t.cat([v[:,-1] for v in states])
                need(np.array_equal(old.bits(target),np.load(sent.D/f'main_hs{l+1:02}.npy',mmap_mode='r')[:,-1]),'native '+str(l))
                layer.float()
                att=layer.self_attn
                ans=[];errs=[];attinc=[];norminc=[]
                for i in range(0,N,40):
                    ix=slice(i,i+40)
                    keys=K[ix].float().repeat_interleave(net.G,1)
                    values=V[ix].float().repeat_interleave(net.G,1)
                    rot=tuple(v[ix] for v in angles)
                    def fn(x,amount):
                        Q,k,v=net.qkv(layer,x[:,None],rot)
                        kk=t.cat((keys,k),2);vv=t.cat((values,v),2)
                        a=(Q@kk.transpose(-1,-2))*att.scaling
                        a=a.masked_fill(~valid[ix],-t.inf).softmax(-1)
                        if l in HEAD:a=a*(1-amount*selected)
                        o=att.o_proj((a@vv).flatten(1))
                        mid=layer.post_attention_layernorm(x+o)
                        return x+o+layer.mlp(mid),o,mid
                    for j in range(2):
                        if l in HEAD:
                            selected=(t.arange(40,device='cuda')[None,:,None,None]==HEAD[l])&sel[j,ix,None,None,:]
                        z=t.zeros((),device='cuda')
                        (y,_,_),(dy,do,dm)=t.autograd.functional.jvp(fn,(h[ix],z),(dh[j,ix],z+1))
                        if j==0:errs.append(y-target[ix].float())
                        ans.append(dy);attinc.append(do);norminc.append(dm)
                error=t.cat(errs).norm()/target.float().norm()
                errors.append(float(error));need(errors[-1]<.01,'local float '+str(l))
                asbatch=lambda a:t.stack(a).reshape(-1,2,40,5120).transpose(0,1).reshape(2,N,5120)
                dhnew=asbatch(ans);da=asbatch(attinc)
                if l<=34:increments.append(da)
                if l<34:increments.append(dhnew-dh-da)
                if l==34:dx=asbatch(norminc).cpu().numpy()
                dh=dhnew
            log('JVP'+str(l),l-27,14)
        head=net.net.lm_head.weight[sum(q['design']['choices'],[])].float()
        norm=net.net.model.norm.float();parts=[len(a) for a in q['design']['choices']]
        def colors(x):
            a=(norm(x)@head.T).split(parts,1)
            y=t.stack([v.logsumexp(1) for v in a],1)
            return y-y.mean(1,keepdim=True)
        color=t.stack([t.autograd.functional.jvp(colors,target.float(),y)[1] for y in dh]).cpu().numpy()
        raw=t.stack(increments).cpu().numpy()
        del states,increments
    log('lock',13,14)
    pieces,res,w,eps=direct(q);na=np.load(sent.D/'main_address.npz')
    x=f64(na['x']);wu=f64(na['up_row']);wg=f64(na['gate_row'])
    W=np.column_stack((wg,wu))
    writes=tangent_read(raw,res,w,eps,W);source=tangent_read(pieces,res,w,eps,W)
    need(np.linalg.norm(writes.sum(0)-dx@W)/np.linalg.norm(dx@W)<.002,'tangent total')
    np.savez(D/'locked.npz',dx=dx,writes=writes,source=source,errors=errors,color=color,
       rank=ranks(x,dx,wu),estimate=forecast(q,x,dx),direct=forecast(q,x,baseline(pieces,res,w,eps)))
    log('done',14,14)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(q==read(D/'questions.json'),'questions')
    arr=dict(np.load(D/'locked.npz'));dx=arr['dx']
    need(all(np.isfinite(a).all() for a in arr.values()) and max(arr['errors'])<.01,'numeric')
    na=np.load(sent.D/'main_address.npz');x=f64(na['x']);wu=f64(na['up_row'])
    need(np.array_equal(arr['rank'],ranks(x,dx,wu)),'ranking')
    need(np.allclose(forecast(q,x,dx),arr['estimate'],atol=1e-9),'prediction')
    tab=[];stats=[]
    for j,k in enumerate(TAGS):
        for i,u in enumerate(q['cases']):
            tab.append(dict(id=u['case_id'],name=u['noun'],field=u['field'],span=k,first=int(arr['rank'][j,i,0,0]),
              change=arr['estimate'][j,i].tolist(),direct=arr['direct'][j,i].tolist(),color=arr['color'][j,i].tolist()))
        for l,a in enumerate(arr['writes'][:,j]):
            stats.append(dict(span=k,module=('A' if l%2==0 else 'M')+str(28+l//2),
                 rms_g=float(np.sqrt(np.mean(a[:,0]**2))),rms_u=float(np.sqrt(np.mean(a[:,1]**2)))))
    return dict(lock=file_sha(D/'locked.npz'),errors=arr['errors'].tolist(),multi=int(masks(q['cases'])[1].any(1).sum())),tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
