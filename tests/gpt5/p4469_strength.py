"""B34 product counterfactuals. Conditional on P4469 observed paths, no new object survey."""
from p4469_audit import (np,BASE,g,m,read,need,b,Path,HERE,src,save,digest,file_sha,validate_plan,f64,execute,
    NAMES,idx,load,threadpool_limits,HUES)
from p4469_cuda import memory
ROOT=BASE/'strength';PF=ROOT/'preflight.json';D=ROOT/'local'
REF='6de66dd7018cf641de036e60b09f9b6542eab1289aceecad2aadf6adbe7ffdcf'
BG=['base','all','full_g1','full_noun','full_k','full_v','early_kv']
ARMS=BG+['reset_'+k for k in BG[1:]]+['transfer_'+k for k in BG[1:]]+['half_in','half_out']
COUNT=16
ARMS+=['in'+str(j) for j in range(COUNT)]+['out'+str(j) for j in range(COUNT)]
RULE=('After path first-token screen. Reuse native B25 full prefix to recover missing attention caches, '
 'B34 inputs from path. All panels both directions. In six upstream contexts restore own U9998 alone; '
 'conversely transfer that one product to natural. Halfway to full and half reset. Compare '
 'base-to-full U9998 with same signed change times column norm ratio at each of 16 OTHER '
 'columns closest in L2 norm to down[9998], deterministic tie by index. Ensure actual relative '
 'write RMS norm within 2% of U9998 globally per direction. BF16 clipping and rounding reported. '
 'Require exact unmodified endpoint replay through B40 and all retained scores; exact equality '
 'to two old interventions. Exploratory contrast on strict different paired directions. U9998 '
 'exceeds these controls if in both orders joint projection >=.10 each way and >max absolute control '
 'by >=.05 with positive 95% lower paired gap vs max over 16, resample unordered pairs. No '
 'exclusivity, no generalization to other high-effect units. Report joint first transitions, not '
 'persistent edits or complete word claims. CUDA BF16 <=1800s GPU>=12GiB host>=9GiB disk 3GiB.')
def design():
    _,q,_=g.design();s=dict(audit=REF,arms=ARMS,seed=4440)
    p=m.base_plan(__file__,[HERE/x for x in ['p4469_path.py','p4469_cuda.py','p4469_audit.py','p4466_address.py','p4466_run.py']],
        'P4469 B34 第 9998 单元等写入强度对照和条件恢复','辨别自然回读的颜色效应与单纯大幅激活。',
        '9998 的首步分差效应大于相同写入范数的其他列。','从已存自然前缀恢复上下文，按列范数匹配，分别注入和恢复。',
        '大幅值、其他并行单元、非自然干预、选中偏差。',RULE,'p4469-strength',len(q['cases']),q,s,
        dict(layers=list(range(25,41)),readouts=['answer'],targets=['B34/U9998'],batch=8,pad=64,
            boundary='Frozen B34 endpoints and counterfactual z. B25-33 only to recover missing natural prefix K/V.'),s)
    p['acquisition'].update(inputs_sha256=digest([x['ids'] for x in q['cases']]),precision='CUDA BF16, FP64 matched control')
    p['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(p)
    return p,q,s
def prior():
    import p4469_audit as a
    need(file_sha(a.D/'index.json')==REF,'audit')
    b.prior(g)
def run(q,s):
    import torch as t
    import p4440_order as old
    from p4466_address import loggers
    old.shared=memory;log=loggers(D,1800);old.log=log;t.manual_seed(4440)
    need(min(g.parent.ram())>=9*2**30 and t.cuda.mem_get_info()[0]>=12*2**30,'quota')
    rt=read(D/'runtime.json');rt.update(seed=4440,shared='IDXGIAdapter3 non-local');save(D/'runtime.json',rt)
    rows=q['cases'];L=len(ARMS);device='cuda'
    background=BG+BG[1:]+['base']*6+['base','all']+['base']*COUNT+['all']*COUNT
    iref=[idx(x) for x in background]
    def bf(a):return t.from_numpy(np.array(a)).view(t.bfloat16).cuda()
    def pack(y):return t.nn.functional.pad(y.transpose(0,1).contiguous(),(0,0,0,64-L))
    def un(y):return y[:,:L].transpose(0,1)
    mate=t.arange(8,device=device)^1
    def swap(y):return y.index_select(0,mate)
    def patch(layer,mid):
        mod=layer.mlp
        z=mod.act_fn(mod.gate_proj(mid))*mod.up_proj(mid)
        u=z[:,0,9998].float();v=z[:,1,9998].float()
        z[:,7:13,9998]=z[:,0:1,9998].clone()
        z[:,13:19,9998]=z[:,1:7,9998]
        z[:,19:21,9998]=((u+v)*.5)[:,None]
        d=(v-u).double()[:,None]*(norms[9998]/norms[cols])[None]
        actual=[]
        for start,sign in [(21,1),(21+COUNT,-1)]:
            a=z[:,start+seq,cols].clone()
            val=(a.double()+sign*d).to(z.dtype)
            z[:,start+seq,cols]=val
            actual.append((val.float()-a.float())*norms[cols])
        doses.append(t.stack([(v-u)*norms[9998],(u-v)*norms[9998]],1))
        controls.append(t.stack(actual,1))
        zunit.append(z[:,:L,9998].clone())
        return mod.down_proj(z)
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        h=list(bf(load('prefix25')).split(8))
        meta=[old.inputs(net,rows[i:i+8])[1:3] for i in range(0,len(rows),8)]
        for l in range(25,34):
            with net.block(l) as layer:
                h=[old.apply(layer,x,mask,rot) for x,(mask,rot) in zip(h,meta)]
            need(np.array_equal(old.bits(t.cat([v[:,-1] for v in h])),load('last'+str(l+1))[:,0]),'clean prefix')
            if l%2==0:log('cache',l-24,39)
        maskset=np.load(g.D/'zones.npz')
        Z={k:t.from_numpy(maskset[k]).cuda() for k in ['all','noun']}
        def flag(mode):
            out=[]
            for key in background:
                field=Z['noun' if key=='full_noun' else 'all']
                groups=t.arange(8,device=device)
                enabled=(groups==1) if key=='full_g1' else (groups>=0)
                cond=key in ('all','full_noun','full_g1','full_'+mode)
                out.append(field[:,None,:,None] & (enabled[None,:,None,None] & cond))
            return t.stack(out)
        km,vm=flag('k'),flag('v')
        ends=[x.transpose(0,1) for x in bf(load('last34')[:,iref]).split(8)]
        doses=[];controls=[];zunit=[]
        for l in range(34,40):
            with net.block(l) as layer:
                if l==34:
                    norms=t.linalg.vector_norm(layer.mlp.down_proj.weight.double(),dim=0)
                    cols=(norms-norms[9998]).abs().argsort(stable=True)
                    cols=cols[cols!=9998][:COUNT];seq=t.arange(COUNT,device=device)
                    save(D/'columns.json',dict(columns=cols.tolist(),norms=norms.tolist()))
                for j,(mask,rot) in enumerate(meta):
                    a=layer.self_attn
                    raw=h[j];Y=ends[j]
                    if l!=39:h[j]=old.apply(layer,raw,mask,rot)
                    Q,K,V=net.qkv(layer,raw,rot)
                    q1,k1,v1=net.qkv(layer,pack(Y),tuple(c[:,-1:].expand(-1,64,-1) for c in rot))
                    def compact(z):return z[:,:,:L].permute(2,0,1,3)
                    def mix(z,w,f):
                        src=z[:,::5].contiguous()
                        y=t.where(f[:,8*j:8*j+8],swap(src)[None],src[None])
                        y[:,:,:,-1]=compact(w)[:,:,::5]
                        return y
                    keys=mix(K,k1,km);vals=mix(V,v1,vm)
                    parts=[]
                    for qs,ks,vs in zip(compact(q1).split(8),keys.split(8),vals.split(8)):
                        def rep(z):return z.flatten(0,1).repeat_interleave(5,1)
                        qx=qs.flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,rep(ks),rep(vs),attn_mask=mask.repeat(len(qs),1,1,1),scale=a.scaling)
                        parts.append(o[:,:,-1].reshape(len(qs),8,5120).contiguous())
                    R=pack(Y)+a.o_proj(pack(t.cat(parts)))
                    mid=layer.post_attention_layernorm(R)
                    ends[j]=un(R+(patch(layer,mid) if l==34 else layer.mlp(mid))).contiguous()
            out=t.cat(ends,1).transpose(0,1)
            prev=[idx(x) for x in BG]+[idx('clamp'),idx('inject')]
            need(np.array_equal(old.bits(out[:,list(range(7))+[7,13]]),load('last'+str(l+1))[:,prev]),'replay'+str(l))
            if l==34:
                np.savez(D/'doses.npz',z=old.bits(t.cat(zunit)),reference=t.cat(doses).cpu().numpy(),matched=t.cat(controls).cpu().numpy())
            log('B'+str(l),9+(l-33)*4,39)
        np.save(D/'last40.npy',old.bits(out))
        result=[]
        for j,x in enumerate(out.transpose(0,1)):
            v=[]
            for y in x.split(64):
                logits=net.logits(t.nn.functional.pad(y,(0,0,0,64-len(y))))[:len(y)].float()
                top,ids=logits.topk(2,1)
                scores=t.stack([t.logsumexp(logits[:,c],1) for c in q['design']['choices']],1)
                v.append(t.cat([scores,ids,top,t.logsumexp(logits,1,keepdim=True)],1))
            result.append(t.cat(v).cpu().numpy())
        np.save(D/'scores.npy',np.stack(result,1))
        log('done',39,39)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];n=len(rows);ar=np.arange(n)
    vals=np.load(D/'scores.npy')
    ref=[idx(x) for x in BG]+[idx('clamp'),idx('inject')]
    need(np.array_equal(vals[:,list(range(7))+[7,13]],load('scores')[:,ref]),'anchors')
    doses=np.load(D/'doses.npz');changes=doses['matched'];native=doses['reference']
    need(np.array_equal(doses['z'][:,:7],load('pre')[:,ref[:7],1]),'products')
    rms=np.sqrt((changes**2).sum(0)/(native[:,:,None]**2).sum(0))
    need(abs(rms-1).max()<.02,'matching dose')
    report=dict(dose_min=float(rms.min()),dose_max=float(rms.max()),source=file_sha(g.D/'index.json'),
        cols=read(D/'columns.json')['columns'],arms=ARMS)
    pred=b.color(vals.reshape(-1,16),q).reshape(n,-1)
    gold=np.array([x['gold'] for x in rows]);target=gold[ar^1]
    ok=np.array([x['strict'] and rows[i^1]['strict'] for i,x in enumerate(rows)])
    diff=ok&np.array([x['panel']=='different' for x in rows]);same=ok&np.array([x['panel']=='same' for x in rows])
    margin=vals[ar,:,target].astype(float)-vals[ar,:,gold]
    delta=margin-margin[:,0:1];full=delta[:,1]
    def calc(mask):
        ids,key=np.unique(ar[mask]//8,return_inverse=True)
        vec=np.zeros((len(ids),len(ARMS)))
        np.add.at(vec,key,full[mask,None]*delta[mask])
        counts=np.random.default_rng(4469).multinomial(len(ids),np.ones(len(ids))/len(ids),4000)
        boot=counts@vec
        boot/=boot[:,1:2]
        est=vec.sum(0)/vec[:,1].sum()
        def gaps(value,control):
            gap=value-abs(control).max(1)
            return dict(effect=float(value[0]),max_control=float(abs(control[0]).max()),lower=float(np.quantile(gap[1:],.025)),
                        upper=float(np.quantile(gap[1:],.975)))
        v=np.vstack((est[None],boot))
        return dict(n=int(mask.sum()),inject=gaps(v[:,13],v[:,21:21+COUNT]),reset=gaps(1-v[:,7],1-v[:,21+COUNT:]))
    for tag in ['NP','PN','both']:report[tag]=calc(diff&np.array([tag=='both' or x['order']==tag for x in rows]))
    report['above_controls']=all(x['effect']>=.1 and x['effect']>x['max_control']+.05 and x['lower']>0
        for tag in ['NP','PN'] for x in [report[tag]['inject'],report[tag]['reset']])
    tab=[dict(case_id=x['case_id'],other=rows[i^1]['case_id'],pair=x['pair'],panel=x['panel'],strict=bool(ok[i]),
        first=pred[i].tolist(),margins=margin[i].tolist()) for i,x in enumerate(rows)]
    stats=[]
    for j,k in enumerate(ARMS):
        base=j-6 if 7<=j<=12 else 1 if j==20 or j>=21+COUNT else 0
        before=pred[:,base]==target;after=pred[:,j]==target
        stats.append(dict(arm=k,n=int(diff.sum()),adopt=int((diff&after).sum()),gain=int((diff&after&~before).sum()),
           loss=int((diff&~after&before).sum()),same_failed=int((same&~after).sum()),
           relative=float(delta[diff,j]@full[diff]/(full[diff]@full[diff])),
           mean_abs_change=float(abs(delta[diff,j]-delta[diff,base]).mean())))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,3)
