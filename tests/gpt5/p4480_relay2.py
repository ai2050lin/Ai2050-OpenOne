"""Freeze signed single-stage causal predictions for individual native B33 hidden MLP products."""
import p4480_tangent as tan, p4480_causal as exp
from p4480_tangent import (flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,LAST,BASE,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,masks,TAGS)
ROOT=BASE/'relay2';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='433e53a31a8b038e67dab59572ddb2801f5e9cb58f2402ca51ac3566fa2a7a73'
EXTRA=['p4480_tangent.py','p4480_cuda.py','p4480_causal.py']
K=32
MODES=['block','single','self32','self128','other_name','neighbor','other_neighbor','other_organ',
        'activation','gradient','random','whole']
RULE=('Development on P4480: B33 fixed as last MLP upstream and largest individual MLP tangent RMS in both spans. '
 'Same two subspan masks. No access to B33 perturbed activations for selection. For each query on natural states '
 'compute dp of B33 products via JVP and B34/9998 up gradient via VJP incl. A34 self. Sort 17408 B33 units on '
 '|dp*gradient|. Predict change in native up if each set restored to natural B33 product using negative sum of '
 'signed terms (one layer only). Lock single,32,128, all, 32 by |dp| or |gradient| or seed4480 random. Also transfer '
 'only the index set from the other name, same-reference dyad neighbor name matched, neighbor name switched or '
 'opposite organ. Baseline templates exposed, causal arms held. Preserve native to hs35, dx replay relative <1e-5. '
 'Primary end single and top32: R>.25 for each change vs blocked and RMS effect squared >2x both marginal rankings '
 'and random for top32 with family lower>0 on difference. Secondary early. Cross-name specificity on flower questions '
 'requires >.10 gain in normalized energy vs OTHER NAME of paired same-color neighbor and family lower>0; '
 'likewise same spelling format own vs other species and own vs other organ. Denominator own32. Contrast measures '
 'causal effect strength in changed vectors only. No lookup at inference or actual edit. 4000 family draws seed4475. '
 'GPU12 GiB free RAM9GiB disk1GiB 2700s.')
def design():
    return tan.study(__file__,'relay2','P4480 由双向导数预测第 33 块单神经元对 9998 的影响',
      '某个中间单元的变化与其下游灵敏度相乘，可预报单独恢复该单元的影响。',
      '只用自然激活选择第 33 块乘积，预报原模型中恢复后的变化，并冻结同色同属对照。',
      RULE+' Retry: resolve dynamic product width 17408; failed before any ranking.',dict(parent=REF,seed=4440,arms=MODES,failure=file_sha(BASE/'relay'/'local'/'index.json')),EXTRA+['p4480_relay.py'])
def prior():
    need(file_sha(exp.D/'index.json')==REF,'previous')
    for m in [exp,tan,sent,paths]:b.prior(m)
def partners(rows):
    i=np.arange(len(rows));other=gpu.alignment(rows)
    for j,u in enumerate(rows):
        name=rows[j^1];near=rows[j^2]
        need(u['taxon']==name['taxon'] and u['name']!=name['name'] and u['name']==near['name'] and
             u['taxon']!=near['taxon'] and u['genus']==near['genus'] and u['family']==near['family'] and
             (j>=340 or u['gold']==near['gold']),'dyad')
    return dict(other_name=i^1,neighbor=i^2,other_neighbor=i^3,other_organ=other)
def choose(activation,strength,response,rows):
    def top(x,k=32):return np.argsort(-abs(x),axis=-1,kind='stable')[...,:k].astype('int16')
    full=top(response,128);own=full[:,:,:32]
    out=dict(single=full[:,:,:1],self32=own,self128=full)
    for key,ix in partners(rows).items():out[key]=own[:,ix]
    out.update(activation=top(activation),gradient=np.broadcast_to(top(strength),own.shape),
               random=np.broadcast_to(np.random.default_rng(4480).permutation(response.shape[-1])[:32].astype('int16'),own.shape))
    return out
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
        errors=[];gain=[]
        for l in range(28,35):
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
                        mlp=layer.mlp
                        z=mlp.act_fn(mlp.gate_proj(mid))*mlp.up_proj(mid)
                        return x+o+mlp.down_proj(z),z,mid
                    if l==34:
                        with t.enable_grad():
                            xx=h[ix].detach().requires_grad_(True)
                            unit=fn(xx,t.zeros((),device='cuda'))[2]@layer.mlp.up_proj.weight[9998]
                            grad=t.autograd.grad(unit.sum(),xx)[0]
                            gain.append(grad@down)
                    for j in range(2):
                        if l in HEAD:
                            selected=(t.arange(40,device='cuda')[None,:,None,None]==HEAD[l])&sel[j,ix,None,None,:]
                        z=t.zeros((),device='cuda')
                        (y,_,_),(dy,do,dm)=t.autograd.functional.jvp(fn,(h[ix],z),(dh[j,ix],z+1))
                        if j==0:errs.append(y-target[ix].float())
                        ans.append(dy);attinc.append(do);norminc.append(dm)
                error=t.cat(errs).norm()/target.float().norm()
                errors.append(float(error));need(errors[-1]<.01,'local float '+str(l))
                asbatch=lambda a:t.stack(a).reshape(-1,2,40,a[0].shape[-1]).transpose(0,1).reshape(2,N,a[0].shape[-1])
                if l==33:
                    dp=asbatch(attinc)
                    down=layer.mlp.down_proj.weight.detach()
                if l==34:
                    dx=asbatch(norminc)
                    norm=(dx-t.from_numpy(np.load(tan.D/'locked.npz')['dx']).cuda()).norm()/dx.norm()
                    need(float(norm)<1.e-5,'tangent replay')
                dh=asbatch(ans)
            log('through'+str(l),l-27,9)
        gw=t.cat(gain)
        response=(dp*gw).cpu().numpy()
        activation=dp.cpu().numpy();strength=gw.cpu().numpy()
        del states,dp,gw,down
    log('selection',8,9)
    selected=choose(activation,strength,response,rows)
    changes=np.stack([np.zeros((2,N)) if k=='block' else -response.sum(2,dtype=float) if k=='whole' else
                   -np.take_along_axis(response,selected[k],axis=2).sum(2,dtype=float) for k in MODES],2)
    np.savez(D/'sets.npz',**selected,changes=changes,derivative_error=float(norm),errors=errors,
       dp=np.take_along_axis(activation,selected['self128'],axis=2),
       grad=np.take_along_axis(np.broadcast_to(strength,response.shape),selected['self128'],axis=2))
    log('done',9,9)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];arr=dict(np.load(D/'sets.npz'))
    need(read(D/'questions.json')==q and all(np.isfinite(x).all() for x in arr.values()),'data')
    need(max(arr['errors'])<.01 and float(arr['derivative_error'])<1e-5,'replay')
    for k,ix in partners(rows).items():need(np.array_equal(arr[k],arr['self32'][:,ix]),'keys')
    for k,w in [('single',1),('self32',32),('self128',128)]:
        v=arr['dp'][:,:,:w]*arr['grad'][:,:,:w]
        need(np.allclose(-v.sum(2,dtype=float),arr['changes'][:,:,MODES.index(k)],atol=1e-8),'terms')
    tab=[];stats=[]
    for j,tag in enumerate(TAGS):
        for i,u in enumerate(rows):tab.append(dict(id=u['case_id'],name=u['noun'],span=tag,top=int(arr['single'][j,i,0]),
            change=arr['changes'][j,i].tolist()))
        for k in range(len(MODES)):stats.append(dict(span=tag,mode=MODES[k],rms=float(np.sqrt(np.mean(arr['changes'][j,:,k]**2)))))
    return dict(lock=file_sha(D/'sets.npz'),replay=float(arr['derivative_error'])),tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
