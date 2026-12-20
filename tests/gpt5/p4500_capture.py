"""Missing name states at preselected depths and unrotated endpoint rows, no edited weights."""
from p4500_base import *
import p4500_ledger as ledger
ROOT=BASE/'capture';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='2ed922724ffc714e9a67ea739ce54c8d693cadd56d1e4b467e70982f0ccab726'
LAYERS=[8,12,19,23]
def prior():prior00();checkmod(ledger,PAR)
def design():
    plan,q,s=plan00(__file__,'capture','保留物名逐词片早期残差与原生查询、键、值投影行',
      '两个头的原生权重直接作用于较早的名称残差可预报部分 V 物种差，检验只看 B11 单个 MLP 写入遗漏多少。',
      'P4499 只留末位，P4489 只留终层归一化输入和分段投影。补物名早期全坐标，取真正的 K、Q 权重和归一化，V 沿用旧表。',
      'Qwen3-14B BF16. Unchanged 1360 eval rows, 3878 name tokens after prefix dedup. '
      'Capture hs8,12,19,23; require equality of terminal states at prior checkpoints, flower-fruit '
      'identity, P4489 V weights and normalized input, P4499 post-RoPE K and Q. Record target head Q/K '
      'weight rows and qk norm weights. Direct V with target RMS on earlier residual, no calibration. '
      'Per head hs23 R>.10 and gain>=.05 lower>0 vs coordinate roll and B11 KRR on within genus '
      'species contrasts both forms. Exposed diagnostic. 4000 family resamples seed4475 CUDA2700s disk192MiB.',
      dict(layers=LAYERS),['p4500_ledger.py'],True,True)
    plan['acquisition']['capture'].update(layers=list(range(31)),boundary='All token components in the name span before B8,12,19,23. Native query and key weight rows of B28/H6 B30/H5.')
    validate_plan(plan)
    return plan,q,s
@threadpool_limits.wrap(limits=3)
def run(q,s):
    save99(D,q,PAR)
    t,old,log=wide.runner(D);rows=testrows(q)
    sel=masks99(q)[0]&(np.arange(N)[:,None]%8<4)
    a,b0=np.where(sel);need(len(a)==3878,'name mask')
    ai=t.as_tensor(a,device='cuda');bi=t.as_tensor(b0,device='cuda')
    use=np.load(ag.seen.D/'slots.npz')['si']>=DEV//2
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        batch=[old.inputs(net,rows[j:j+8]) for j in range(0,N,8)]
        states=[v[0] for v in batch];meta=[v[1:3] for v in batch]
        del batch
        for l in range(31):
            if l in cap.LAYERS:
                need(np.array_equal(old.bits(t.cat([x[:,-1] for x in states])),np.load(cap.D/f'hs{l}.npy')),'terminal')
            if l in LAYERS or l in HEAD:
                z=t.cat(states);h=z[ai,bi]
                need(t.equal(h,z[ai+4,bi]),'prefix')
                if l in LAYERS:np.save(D/f'n{l}.npy',old.bits(h))
                del z
            with net.block(l) as layer:
                if l in HEAD:
                    a0=layer.self_attn;ln=layer.input_layernorm;head=HEAD[l];g=head//net.G
                    sl=slice(g*128,(g+1)*128);sq=slice(head*128,(head+1)*128)
                    ref=np.load(ag.seen.D/f'b{l}.npz')
                    need(np.array_equal(old.bits(ln(h)),ref['x'][use]) and np.array_equal(old.bits(a0.v_proj.weight[sl]),ref['V']),'V')
                    need(a0.q_proj.bias is None and a0.k_proj.bias is None and np.array_equal(old.bits(ln.weight),ref['gamma']),'norm')
                    x=np.load(rec.D/f'head{l}.npz')['q'][DEV:,0]
                    keys=np.load(cap.D/f'keys{l}.npy')
                    for j,(m,r) in enumerate(meta):
                        Q,K,V=net.qkv(layer,states[j],r);ix=slice(8*j,8*j+8)
                        valid=m[:,:,-1,:].reshape(8,64)
                        need(np.array_equal(old.bits(Q[:,head,-1]),x[ix]) and
                             np.array_equal(old.bits(K[:,head][valid]),keys[ix][valid.cpu().numpy()]),'QK')
                    np.savez(D/f'rows{l}.npz',K=old.bits(a0.k_proj.weight[sl]),Q=old.bits(a0.q_proj.weight[sq]),
                         k=old.bits(a0.k_norm.weight),q=old.bits(a0.q_norm.weight),
                         keps=float(a0.k_norm.variance_epsilon),qeps=float(a0.q_norm.variance_epsilon),start=sl.start,qstart=sq.start)
                if l<30:
                    for j,(m,r) in enumerate(meta):states[j]=old.apply(layer,states[j],m,r)
            log('block'+str(l),l+1,31)
def norm(x,g,e):
    return x*(g/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+e))
def direct(x,l,kind):
    v=np.load(ag.seen.D/f'b{l}.npz');p=np.load(D/f'rows{l}.npz')
    a=norm(x,f64(v['gamma']),float(v['epsilon']))
    if kind=='V':return a@f64(v['V']).T
    return norm(a@f64(p[kind]).T,f64(p[kind.lower()]),float(p[kind.lower()+'eps']))
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    n,_,_,y=tk.inputs(q)
    ref=np.load(tk.D/'token.npz')['product'].astype(float)
    out=[];tab=[];z={}
    for j,l in enumerate(HEAD):
        sl=slice(j*128,j*128+128)
        vectors={'actual':y[:,sl],'B11':ref[:,sl]}
        for a in LAYERS:
            x=f64(np.load(D/f'n{a}.npy'))
            vectors['n'+str(a)]=direct(x,l,'V')
        vectors['roll']=direct(np.roll(x,1,1),l,'V')
        pred={k:ag.pairdiff(pool98(v,n)) for k,v in vectors.items()}
        for i,fr in enumerate(FRAMES):
            tag=str(l)+'_'+fr
            g=z[tag]={}
            t=pred['actual'][i];allp={k:v[i] for k,v in pred.items() if k!='actual'}
            for k,v in allp.items():
                r=g[k]=stats99(q,t,v,allp['B11'])
                r['roll']=stats99(q,t,v,allp['roll'])['gain']
                r['all']=bool(r['passed'] and r['roll'][0]>=.05 and r['roll'][1]>0)
                out.append(dict(target=tag,method=k,R=r['R'][0],low=r['R'][1],high=r['R'][2],passAll=r['all']))
            tab.extend(rows00(q,tag,t,allp,list(allp)))
        log('head'+str(l),j+1,2)
    return z,tab,out
if __name__=='__main__':wide.launch(ROOT,design,run,score,prior,True)
