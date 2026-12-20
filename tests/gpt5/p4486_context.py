"""Move a fixed directional input across natural processing contexts. No fitting."""
import p4486_pair as pair,p4486_tangent as tan,p4486_effect as eff,p4486_risk as risk
from p4486_pair import *
ROOT=BASE/'context';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='8605237453d3cd69a676e7a832d84b034e573c69846a7c720027b7912edb5e3a'
DIR=['local','species','name','part','family','to31','to34','to36','clamp','full','center']
J=len(DIR);colors=tan.colors
def design():
    return init(__file__,'context','固定物种差交换计算背景，核查 9998 和全词表风险',
        '预测双头作用的精度依赖接收者各层的局部反应。用其他科的局部反应将下降，单靠直连或换最终归一化不能解释。',
        '输入方向固定，改用同属另一种、本种异名、另一部位、外科轨迹算导数，再按区段还原接收方。另预测钳制 9998 的净变化与全词表首选。',
        'Retrospective falsification of exposed P4486 results. Freeze single permutation by family, '
        'same panel/name form/part. No fitted or selected layer. Compare J at other trajectory on '
        'identical matched alias direction with receiver final readout vs donor final. Require local '
        'R > other-family by .05 lower>0 for same and overlap panels; report different species and '
        'early returns at hs31/34/36. Full effect vs residual after removing J through unit 9998, '
        'natural plus tangent evaluated by original complete vocabulary. Include J on previous full and center '
        'to make risk estimates from all vocab. R centered 11. Local tangent parity within 1e-5 RMS, '
        'native boundary exact, FP32 error<.01. 4000 family draws. GPU 2700s 1GiB.',
        build(),dict(parent=PAR,dirs=DIR),['p4486_pair.py','p4486_tangent.py','p4486_effect.py','p4486_risk.py'],
        True,boundary='NP B28 to answer; terminal two heads, B34/9998, final readout')
def prior():
    need(file_sha(BASE/'verification.json')==PAR,'initial')
    tan.prior()
    for mod in [tan,eff,risk]:b.prior(mod)
def perms(q):
    f=families(q);a=np.arange(N)
    from scipy.optimize import linear_sum_assignment
    rng=np.random.default_rng(4486)
    g=np.empty(len(f),int)
    for sl in SPLITS.values():
        ids=np.arange(len(f))[sl];x=f[ids]
        i,j=linear_sum_assignment(rng.random((len(ids),len(ids)))+1000*(x[:,None]==x[None,:]))
        g[ids[i]]=ids[j]
    need(np.all(f!=f[g]) and len(set(g))==170,'foreign')
    P=g[a//8]*8+a%8
    return np.stack([a,a^2,a^1,a^4,P,P,P,P,a,a,a])
def ratios(q,fc0):
    # Unchanged natural replay of the entire word score distribution.
    pred=np.load(tan.D/'pred.npz')
    for k,j in [('local',2),('center',0),('full',6)]:
        x=pred['dy'][j,:,:11]
        need(np.linalg.norm(x-fc0[DIR.index(k),:,:11])/np.linalg.norm(x)<1e-5,k)
@threadpool_limits.wrap(limits=3)
def run(q,s):
    save(D/'protocol.json',dict(questions=digest(q),baseline=info(q)))
    t,old,log=base.n.runner(D,2700,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'][:N];ix0=grid()[0]
    P=perms(q);inv=np.argsort(P,axis=1);sig=tan.signals(tan.get_terms(tan.D))
    allsig=np.stack([sig[tan.DIR.index(k if k in ['full','center'] else 'alias'),P[j]] for j,k in enumerate(DIR)])
    lookup=t.from_numpy(inv).cuda();stops={31:5,34:6,36:7}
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
                        direction=t.from_numpy(allsig[:,:,list(HEAD).index(l)]).float().cuda()
                    if l in stops:
                        row=stops[l];dh[row]=dh[row][lookup[row]]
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
                            if j==8 and l==34:dy=dy-dz[:,None]*ml.down_proj.weight[:,9998][None]
                            local.append(dy);du.append(dz)
                        new.append(t.stack(local))
                        if l==34:unit0.append(t.stack(du))
                    if l==34:unitpred=t.cat(unit0,1).cpu().numpy()
                    error=float(t.cat(errs).norm()/target.float().norm());need(error<.01,'replay '+str(l))
                    errors.append(error);dh=t.cat(new,1)
                    traj.append(dh.norm(dim=-1).cpu().numpy())
            if l%2 or l>=28:log('B'+str(l),l+1,41)
        # Unpermute the contexts. Partial returns have already been put in recipient order.
        own=t.stack([dh[j][lookup[j]] if 1<=j<=4 else dh[j] for j in range(J)])
        out=t.stack([target.float()+own[j] for j in [9,10]]+
          [target.float()+own[10]+own[0],target.float()+.25*own[0],target.float()],1).to(target.dtype).contiguous()
        raw=base.util.logits(t,net,out)
        need(np.array_equal(raw[:,-1,:15],baseline(q)[:N,:15]),'natural vocabulary')
        local=colors(t,net,q,target,own);ratios(q,local)
        swapped=colors(t,net,q,target,dh)[:5,:,:11]
        foreign=np.stack([swapped[j,inv[j]] for j in range(5)])
        np.savez_compressed(D/'context.npz',dy=local,other=foreign,raw=raw,permutation=P,errors=np.array(errors))
    log('end',41,41)
def test(z,y,f):
    a=eff.group(eff.half(y,'alias'));d=eff.group(eff.half(y,'clamp'))
    p=[eff.group(v[:,:11].astype(float)) for v in z['dy']]
    res={DIR[k]:flow.prev.test_forecast(a,p[0],p[k],f) for k in range(1,8)}
    ctl={DIR[k]:flow.prev.test_forecast(a,p[0],eff.group(z['other'][k].astype(float)),f)['simple'] for k in range(1,5)}
    out=dict(against=res,alternative=ctl,unit=flow.prev.test_forecast(a-d,p[0]-p[8],np.zeros_like(a),f))
    r0=1-((a-p[0])**2).sum(1)/np.maximum(1e-14,(a*a).sum(1))
    out.update(median=float(np.median(r0)),positive=int((r0>0).sum()))
    return out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw=np.load(eff.D/'scores.npy');x=center(raw)
    data=dict(np.load(D/'context.npz'));fore=data['raw']
    need(np.array_equal(perms(q),data['permutation']) and data['errors'].max()<.01,'geometry')
    ratios(q,data['dy']);pick=lambda v:b.color(v.reshape(-1,16),q).reshape(v.shape[:2])
    before=pick(raw);after=pick(fore);report={};tab=[];stats=[];f=families(q)
    arms=['full','center','alias+','small+']
    for k,sl in SPLITS.items():
        ix=slice(sl.start*8,sl.stop*8)
        d=test({name:data[name][:,ix] for name in ('dy','other')},x[ix],f[sl])
        report[k]=d
        for j,u in enumerate(arms):
            z=eff.idx(u);actual=before[ix,z];change=actual!=before[ix,0]
            guard=after[ix,j]==before[ix,0]
            stats.append(dict(panel=k,arm=u,n=len(actual),correct=int((actual==after[ix,j]).sum()),
                unchanged=int((~change).sum()),events=int(change.sum()),refuse=int((~guard).sum()),
                missed=int((guard&change).sum()),exact_tokens=int((fore[ix,j,11]==raw[ix,z,11]).sum())))
    for i,v in enumerate(q['cases'][:N]):
        tab.append(dict(id=v['case_id'],prediction=after[i].tolist(),actual=before[i,[eff.idx(u) for u in arms]].tolist()))
    report['passed']=all(report[k]['against']['family']['passed'] for k in ['same','overlap'])
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
