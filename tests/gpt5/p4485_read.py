"""Counterfactual decomposition of terminal attention on a name-first record."""
import p4485_forecast as fc
from p4485_forecast import *
ROOT=BASE/'read';D=ROOT/'local';PF=ROOT/'preflight.json'
PARENT='5bcac9976eac90327fdf87782e1dc8bade4d8d40b2dd3945f4e9d4ac7d64fff4'
ARMS=['base','self','end','early','all','c','m','o','cm','co','mo','cmo','q','other',
      'alias','neighbor','roll','qz','cmz','allz']
L=len(ARMS);idx=ARMS.index
def design():
    return init(__file__,'read','整段物名的词片阻断与花果双头查询分解',
      '物名在前时花果共用物名键值，末位查询在物名内部的选择可能传递物种与部位的交互。',
      '新顺序下独立遮挡末片、前片、全部值；双头固定自然分量交换花果，分解条件值、物名总质量、其余内容。',
      '680 exposed cases. Old forecast primary criteria frozen in forecast. Arms end early all V=0 cascade. '
      'At B28 H6 B30 H5 terminal, pin both outputs relative to clean H by the full 2^3 factorial swap with other '
      'part, c=name conditional value m=name mass o=outside conditional. Natural float32 decomposition error '
      '<1% relative RMS vs BF16, name K and V exact across parts, Q-only replay name conditional relative RMS '
      '<1e-4. Full head direct other as sensitivity. q=other terminal Q against clean receiver K,V. Main target '
      'I=species by organ double difference in 11 centered scores. Fraction toward opposite-part scores on I. '
      'Within-name c effect >.05 lower>0 and above m and o each by >.05 lower>0 to advance as dominant. '
      'Transfer natural part change vector from alternate name (alias) vs same-genus other species alternate '
      '(neighbor) or rotated alias, unscaled. Require gain>.05 lower>0 vs both and alias effect>.10 lower>0, '
      'RMS doses matched within .95..1.05. Compare generic part effects, 9998 clean clamp and changed answers '
      'descriptively. 4000 family resamples seed4475. Base and self parity. 2700s GPU, 1 GiB.',
      cases(),dict(parent=PARENT,arms=ARMS,head=[list(u) for u in HEAD.items()]),['p4485_forecast.py'],True,
      boundary='All name tokens; terminal B28/H6 B30/H5, B34/9998 and answer')
def prior():
    fc.prior();b.prior(fc);need(file_sha(fc.D/'index.json')==PARENT,'frozen')
def run(q,s):
    save(D/'questions.json',q)
    t,old,log=base.n.runner(D,2700,12);t.backends.cuda.matmul.allow_tf32=False
    log('name',0,41)
    rows=q['cases'];N=len(rows);need(N==680 and L<=64,'questions')
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    def other(x):return x.roll(340,0)
    def error(x,y):return float((x-y).norm()/y.norm())
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        reg=t.tensor(paths.role(rows),device='cuda')
        N0=reg==2;out0=(reg!=0)&~N0
        masks=t.from_numpy(br.masks(rows)).cuda()
        masks=t.cat([masks,N0[None]])
        need(t.equal(reg[:340],reg[340:]),'paired')
        ref=dict(np.load(pr.D/'main_raw.npz'))
        states=[];meta=[];ends=[]
        for i in range(0,N,8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8])
            states.append(x);meta.append((mask,rot))
        for l in range(40):
            check_write(D,2**30);keep={}
            def store(k,val):keep.setdefault(k,[]).append(val.contiguous().clone())
            with net.block(l) as layer:
                ml=layer.mlp;att=layer.self_attn
                if l in HEAD:
                    h=HEAD[l];sl=slice(h*128,(h+1)*128)
                    H=t.from_numpy(ref[str(l)][:680].copy()).view(t.bfloat16).cuda().float()
                    chunks=[]
                    for raw,(_,rot) in zip(states,meta):
                        q0,k0,v0=net.qkv(layer,raw,rot)
                        chunks.append((q0[:,h,-1].clone(),k0[:,h].clone(),v0[:,h].clone()))
                    Q,K0,V0=[t.cat(u).float() for u in zip(*chunks)]
                    del chunks,q0,k0,v0
                    for data in [K0,V0]:need(t.equal(data[N0],other(data)[N0]),'K V identity')
                    def split(qx):
                        score=(K0*qx[:,None]).sum(-1)*att.scaling
                        def prob(keep):return score.masked_fill(~keep,-t.inf).softmax(1)
                        def avg(mask):return (prob(mask)[:,:,None]*V0).sum(1)
                        return (prob(reg!=0)*N0).sum(1,keepdim=True),avg(N0),avg(out0)
                    def combine(m,c,o):return m*c+(1-m)*o
                    mass,C,O=split(Q);M1,C1,O1=split(other(Q))
                    ideal=combine(mass,C,O);qonly=combine(M1,C1,O1)
                    err=error(ideal,H);errc=error(C1,other(C))
                    need(err<.01 and errc<1e-4,'split')
                    target={}
                    for k in ['c','m','o','cm','co','mo','cmo']:
                        target[k]=H+(combine(other(mass) if 'm' in k else mass,other(C) if 'c' in k else C,
                            other(O) if 'o' in k else O)-ideal)
                    target.update(q=H+(qonly-ideal),other=other(H))
                    rows0=t.arange(680,device='cuda');delta=other(H)-H
                    target.update(alias=H+delta[rows0^1],neighbor=H+delta[rows0^3],
                        roll=H+delta[rows0^1].roll(1,-1))
                    target.update(qz=target['q'],cmz=target['cm'])
                    for k,y in [('mass',mass),('c',C),('outside',O),('qmass',M1),('qother',O1)]:
                        store(k,y)
                    store('err',t.tensor([err,errc],device='cuda'))
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<28:
                        if l==27:ends.append(states[j][:,-1][None].expand(L,-1,-1).contiguous())
                        continue
                    Y=ends[j]
                    _,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,6):
                        end=min(L,beg+6);size=end-beg;cut=slice(beg,end)
                        def kv(z,y):
                            buf=z[None].expand(size,-1,-1,-1,-1).clone()
                            buf[:,:,:,-1]=y[cut];return buf
                        a=kv(K,k1);v=kv(V,v1)
                        if l in HEAD:
                            for r,k in enumerate(ARMS[cut]):
                                if k in ('end','early','all','allz'):
                                    v[r,:,h].masked_fill_(masks[idx(k[:3] if k=='allz' else k)-2,ix,:,None],0.)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        need(t.equal(heads[0,:,sl].float(),H[ix]),'natural head')
                        heads[1,:,sl]=heads[0,:,sl]
                        for k,x in target.items():heads[idx(k),:,sl]=x[ix].to(heads.dtype)
                        store('dose',(heads[[idx(k) for k in ['alias','neighbor','roll']],:,sl].float()-H[ix]).norm(dim=-1).T)
                    pre=pack(Y)+att.o_proj(pack(heads))
                    mid=layer.post_attention_layernorm(pre)
                    if l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        store('z',z[:,:L,9998])
                        for k in ['qz','cmz','allz']:z[:,idx(k),9998]=z[:,0,9998]
                        M=ml.down_proj(z)
                    else:M=ml(mid)
                    ends[j]=unpack(pre+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'base')
                if keep:
                    np.savez(D/f'block{l}.npz',**{k:old.bits(t.cat(v)) if k=='z' else t.cat(v).cpu().numpy() for k,v in keep.items()})
            if l%2:log('B'+str(l),l+1,41)
        out=t.cat(ends,1).transpose(0,1).contiguous()
        np.save(D/'scores.npy',base.util.logits(t,net,out));log('done',41,41)

def evaluation(x,f):
    b0=x[:,0];I=lambda y:prev.double(prev.grid(y)).reshape(85,-1)
    delta=np.roll(b0,340,0)-b0
    align=lambda y:flow.alignment(I(y),I(delta),f)
    part=lambda y:flow.alignment(y.reshape(2,85,-1).transpose(1,0,2).reshape(85,-1),
          delta.reshape(2,85,-1).transpose(1,0,2).reshape(85,-1),f)
    shift={k:x[:,j]-b0 for j,k in enumerate(ARMS)}
    net={k:align(shift['c']-shift[k]) for k in ['m','o']}
    alias={k:align(shift['alias']-shift[k]) for k in ['neighbor','roll']}
    effects={k:align(v) for k,v in shift.items()}
    avg={}
    import itertools
    for k in 'cmo':
        tmp=[]
        for p0 in itertools.permutations('cmo'):
            before=p0[:p0.index(k)]
            lookup=lambda seq:shift[''.join(e for e in 'cmo' if e in seq) or 'base']
            tmp.append(lookup(before+(k,))-lookup(before))
        avg[k]=align(np.mean(tmp,axis=0))
    good=lambda v:v[0]>.05 and v[1]>0
    return dict(I=effects,part={k:part(v) for k,v in shift.items()},allocation=avg,net=net,alias=alias,
        within=all(good(v) for v in [*net.values(),effects['c']]),
        transfer=all(good(v) for v in [*alias.values(),effects['alias']]) and effects['alias'][0]>.1,
        z={k:align(shift[k]-shift[k+'z']) for k in ['q','cm']})
def forecast(q,x,pick):
    a=dict(np.load(fc.D/'locked.npz'));f=prev.fam(q);res={}
    for j,k in enumerate(['end','early','all']):
        actual=x[:,idx(k)]-x[:,0];pred=a['guess'][:,j]
        methods={'species':lambda t:rt.direction(t[:,None].repeat(rt.L,1))[0],
            'joint':lambda t:prev.double(prev.grid(t)).reshape(85,-1),
            'absolute':lambda t:prev.grid(t).reshape(85,-1)}
        res[k]={}
        for key,fn in methods.items():
            U=fn(actual);V=fn(pred)
            test=flow.prev.test_forecast(U,V,fn(pred[np.arange(680)^1]),f)
            test['zero']=flow.prev.test_forecast(U,V,np.zeros_like(U),f)['passed']
            res[k][key]=test
    norm=lambda z:np.linalg.norm(z,axis=-1)
    larger=lambda z:z[:,1]>z[:,0]
    tar=larger(norm(x[:,2:4]-x[:,:1]))
    hits={k:float(np.mean(tar==v)) for k,v in dict(mass=larger(a['mass']),value=larger(a['amp']),
        count=a['n']>2,last=np.zeros(680,bool),old=larger(norm(a['guess']))).items()}
    y=pick[:,0]!=pick[:,idx('all')]
    def auc(z):
        c=z[y,None]-z[~y];return float(np.mean((c>0)+.5*(c==0))) if c.size else None
    return dict(tests=res,hit=hits,early=int(tar.sum()),flip_auc=dict(
        margin=auc(-a['margin']),pulse=auc(norm(a['pulse'])),old=auc(norm(a['guess'][:,2]))),
        passed=res['all']['species']['zero'] and res['all']['species']['passed'])
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw=np.load(D/'scores.npy');z=np.load(D/'block34.npz')['z']
    need(np.isfinite(raw).all() and np.array_equal(raw[:,0],raw[:,1]) and q==read(D/'questions.json'),'baseline')
    ref=np.load(pr.D/'main_raw.npz')
    need(np.array_equal(raw[:,0,:15],ref['scores'][:680,:15]) and np.array_equal(z[:,0],ref['z'][:680]),'old')
    f=prev.fam(q);pick=b.color(raw.reshape(-1,16),q).reshape(680,L);x=center(raw)
    report=dict(transfer=forecast(q,x,pick),color=evaluation(x,f),unit=evaluation(f64(z)[:,:,None],f),heads={})
    match=True
    for l in HEAD:
        d=np.load(D/f'block{l}.npz')
        need(d['err'][0]<.01 and d['err'][1]<1e-4,'decomposition')
        root=lambda t:np.linalg.norm(t[:340].astype(float)-t[340:])
        mass,C,O=[d[k].astype(float) for k in ('mass','c','outside')]
        den=root(mass*C+(1-mass)*O);mid=lambda x:(x[:340]+x[340:])*.5
        val=lambda a,b:float(np.linalg.norm(a*(b[:340]-b[340:]))/den)
        dose=[rt.normratio(d['dose'][:,[0,i]]) for i in (1,2)]
        match=match and all(.95<=u<=1.05 for u in dose)
        report['heads'][str(l)]=dict(err=d['err'].tolist(),dose=dose,mass=mass.reshape(2,340).mean(1).tolist(),
            relative=dict(c=val(mid(mass),C),m=val(mid(C-O),mass),o=val(mid(1-mass),O)))
    report['alias_pass']=report['color']['transfer'] and match
    valid=np.array([i<340 and v['gold']==pick[i,0] for i,v in enumerate(q['cases'])])
    need(valid.sum()==207,'flower baseline')
    tab=[dict(id=v['case_id'],noun=v['noun'],field=v['field'],color=pick[i].tolist()) for i,v in enumerate(q['cases'])]
    stats=[]
    for j,k in enumerate(ARMS):
        flip=pick[:,0]!=pick[:,j]
        stats.append(dict(arm=k,changed=int(flip.sum()),loss=int((flip&valid).sum()),
            both=int((flip&(pick[:,0]>=0)&(pick[:,j]>=0)).sum()),
            I=report['color']['I'][k][0],part=report['color']['part'][k][0],unit=report['unit']['I'][k][0]))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
