"""Swap the operating point of derivative factors only. Fixed finite intervention reference."""
import p4486_pair as pair,p4486_tangent as tan,p4486_effect as eff,p4486_context as ctx
from p4486_pair import *
ROOT=BASE/'pieces';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='70b62999dac3921c6941c2b40b981a6b1677f25cce70eb83a5d2df37cb997534'
DIR=['local']+[str(start)+mode for start in (31,34,37) for mode in ('att','mlp','both')]+['31gate','31up','31norm','31product','all']
J=len(DIR)
def design():
    return init(__file__,'pieces','花果交换局部导数，分离注意力和 MLP 的条件依赖',
      '在相同物名定向输入下，B31–33 内 MLP 的局部乘积变化比注意力更影响花果条件下的传递。',
      '保持自然轨迹和输入方向，成对替换花或果时各块的局部导数。对三段等长窗口作对照，拆开归一化和乘积两路。',
      'Exposed post-analysis, no refit. B31..33 selected from previous switching tests. Compare alternate-part '
      'derivative in attention only including input norm, MLP only including post-attention RMSNorm and both. '
      'Matched windows B34..36 and B37..39. Fixed direction using actual matched alias signed half effect. '
      'Primary MLP specificity if R loss vs attention >.05 lower>0 and loss vs local >.05 lower>0 '
      'on 85 and 38. Isolate product coefficients on gate and up increments and RMS derivative. No claim of '
      'necessity or organ storage. All-part vs prior context and local J relative RMS<.001. Local BF16 boundary '
      'exact; FP32 replay error<.01. CPU score 4000 family samples seed4475. 2700s CUDA, disk 1GiB.',
      build(),dict(parent=PAR,arms=DIR),['p4486_pair.py','p4486_tangent.py','p4486_effect.py','p4486_risk.py','p4486_context.py'],
      True,boundary='Terminal NP, input B28/H6 and B30/H5, B31-39 attention, RMS and SwiGLU, 11 scores')
def prior():
    need(file_sha(BASE/'complete.json')==PAR,'prior')
    tan.prior()
    for m0 in [tan,eff,ctx]:b.prior(m0)
@threadpool_limits.wrap(limits=3)
def run(q,s):
    save(D/'protocol.json',dict(questions=digest(q),baseline=info(q)))
    t,old,log=base.n.runner(D,2700,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'][:N];ix0=grid()[0]
    delta=tan.signals(tan.get_terms(tan.D))[tan.DIR.index('alias')]
    swap=t.arange(40,device='cuda')^4
    with t.no_grad():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices'];need(net.G==5,'group')
        states=[];meta=[]
        for i in range(0,len(rows),8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        valid=t.cat([m[0][:,:,-1:] for m in meta[:N//8]])
        angles=tuple(t.cat([m[1][j][:,-1:] for m in meta[:N//8]]).float() for j in range(2))
        reg=t.tensor(paths.role(rows),device='cuda')
        extra=[];errors=[];allparts={};traj=[]
        dh=t.zeros(J,N,5120,device='cuda')
        for l in range(40):
            check_write(D,2**30)
            with net.block(l) as layer:
                layer.requires_grad_(False)
                if l<28:
                    states=[old.apply(layer,y,mask,rot) for y,(mask,rot) in zip(states,meta,strict=True)]
                else:
                    h=t.cat([v[:,-1] for v in states[:N//8]]).float()
                    if l in HEAD:
                        direction=t.from_numpy(delta[:,list(HEAD).index(l)]).float().cuda()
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
                            return x+o
                        pin=t.zeros((40,128),device='cuda')
                        if l in HEAD:
                            if i==0:
                                clean=f64(np.load(fresh.D/f'main_{l}.npz')['head'][ix0,:128])
                                native=t.from_numpy(clean).float().cuda()
                            pin=native[ix]
                        local=[]
                        for j,tag in enumerate(DIR):
                            mode='local'
                            if tag=='all':mode='both'
                            elif tag!='local' and int(tag[:2])<=l<int(tag[:2])+3:mode=tag[2:]
                            att_swap=mode in ['att','both']
                            dx=dh[j,ix]
                            vec=direction[ix] if l in HEAD else t.zeros_like(pin)
                            if att_swap:dx=dx[swap];vec=vec[swap]
                            pre,dc=t.autograd.functional.jvp(fn,(h[ix],pin),(dx,vec))
                            if att_swap:dc=dc[swap]
                            norm=layer.post_attention_layernorm
                            if j==0:
                                m0=norm(pre);g=ml.gate_proj(m0);u=ml.up_proj(m0)
                                y=pre+ml.down_proj(ml.act_fn(g)*u)
                                errs.append(y-target[ix].float())
                                r0=(pre.square().mean(1,keepdim=True)+norm.variance_epsilon).rsqrt()
                                g0=g.sigmoid()
                                gate=u*g0*(1+g*(1-g0));up=ml.act_fn(g)
                            def take(x,name):return x[swap] if mode in ['both','mlp',name] or (
                                mode=='product' and name in ('gate','up')) else x
                            a=take(pre,'norm');r1=take(r0,'norm')
                            dm=norm.weight*r1*(dc-a*(a*dc).mean(1,keepdim=True)*r1.square())
                            dz=take(gate,'gate')*ml.gate_proj(dm)+take(up,'up')*ml.up_proj(dm)
                            local.append(dc+ml.down_proj(dz))
                        new.append(t.stack(local))
                    error=float(t.cat(errs).norm()/target.float().norm());need(error<.01,'replay '+str(l))
                    errors.append(error);dh=t.cat(new,1)
            if l%2 or l>=28:log('B'+str(l),l+1,41)
        out=tan.colors(t,net,q,target,dh)[:,:,:11]
        np.savez_compressed(D/'response.npz',y=out,error=np.array(errors))
    log('complete',41,41)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    y=center(np.load(eff.D/'scores.npy'));u=eff.half(y,'alias')
    z=np.load(D/'response.npz');p=z['y'].astype(float)
    prev=np.load(ctx.D/'context.npz')['dy']
    dif=[float(np.linalg.norm(p[i]-prev[j,:,:11])/np.linalg.norm(prev[j,:,:11])) for i,j in [(0,0),(-1,3)]]
    need(max(dif)<.001 and z['error'].max()<.01,'prior parity')
    rep=dict(parity=dif);tab=[];stats=[]
    for key,sl in SPLITS.items():
        f=families(q)[sl];ix=slice(8*sl.start,8*sl.stop);g=eff.group(u[ix])
        comp=lambda a,b:flow.prev.test_forecast(g,eff.group(p[DIR.index(a),ix]),eff.group(p[DIR.index(b),ix]),f)
        tests={k:comp('local',k) for k in DIR}
        net=comp('31att','31mlp')['gain']
        high=lambda v:v[0]>.05 and v[1]>0
        rep[key]=dict(tests=tests,net=net,passed=bool(high(net) and high(tests['31mlp']['gain'])))
        for k,v in tests.items():
            stats.append(dict(panel=key,swap=k,R=v['simple'][0],loss=v['gain'][0],lo=v['gain'][1],hi=v['gain'][2]))
        tab.append(dict(panel=key,actual=len(g),net=net))
    rep['passed']=rep['same']['passed'] and rep['overlap']['passed']
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
