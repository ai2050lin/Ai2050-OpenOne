"""Matched 2x2 interaction ablations. Scored on real continuations, diagnostics only."""
import p4482_lock as lk
from p4482_lock import (init,source,sent,paths,b,src,BASE,file_sha,read,save,need,f64,threadpool_limits,
    double,grid,fam,center,flow,np,execute,base,check_write,HUES,lines)
ROOT=BASE/'factor';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='1a4336884834a85b68bd85abb3d2e4be18119db4a3cbae8d610a65ae9c8b4c23'
GROUP=['unit','top32','select','rest','active','random','all']
JOBS=[(g,'I') for g in GROUP]+[(g,k) for g in ['unit','select','all'] for k in ['cross','up','gate','part','entity']]
TAGS=[g+'_'+k for g,k in JOBS]
ARMS=['base','self']+TAGS+[k+'_roll' for k in TAGS]
L=len(ARMS)
RULE=('Qwen3-14B fixed P4478 680 sentence cases. For each 2 species x 2 parts within name, '
 'subtract just the interaction from native B34 post-product z at terminal, plus rotated down-write control. '
 'Also remove just species, part, and separately the contributions to I(z) of pre-existing I(up), '
 'I(SiLU(g)) and cross of their main effects. BF16 product rounding residual separate. Exact baseline '
 'and self terminal at hs35..40, first 15 score columns. Primary: reduce projected I of centered color '
 'log masses, >.05 above rotation (norm ratio .95..1.05), lower>0 by paired family bootstrap (4000,4475). '
 'For fixed 128 additionally beat active and random 128 by .05 lower>0. For direct multiplication hypothesis '
 'require cross projection on I(z)>.5 lower>0 and cross intervention pass. Unit and 128 primary, others '
 'diagnostic including all, remainder, top32. Report ordinal color changes separately. Previously exposed '
 'baseline data. Perturbations use matched counterfactuals, not deployable edits. CUDA 2700s, 1GiB reserve.')
def design():
    return init(__file__,'factor','交叉主效应与输入交互的分离干预',
        'B34 在门乘法处把物名与部位组合为颜色差异，9998 或固定单元组贡献能超过等强方向对照。',
        '分解同属两物两部位的乘积，逐项减去交互并通过余层，比较同预算强激活组、随机组、错位写入。',
        RULE,dict(lock=REF,frozen=file_sha(lk.D/'locked.npz'),arms=ARMS),['p4482_lock.py'],True,
        range(28,41),'B34 terminal z and terminal hs35..40')
def prior():
    b.prior(lk);need(file_sha(lk.D/'index.json')==REF,'lock')
    source(sent,['main_address.npz','main_B34.npz','main_base.npz','questions.json']+
        [f'main_hs{k:02d}.npy' for k in range(35,41)])
    source(paths,['prefix.npy'])
def groups(h):
    need(h['select'][0]==9998,'rank')
    return dict(unit=[9998],top32=h['select'][:32],select=h['select'],rest=h['select'][1:],
                active=h['active'],random=h['random'],all=slice(None))
def run(q,s):
    save(D/'questions.json',q);cuda(D,q,dict(np.load(lk.D/'locked.npz')))
def cuda(d,q,locked):
    t,old,log=base.n.runner(d,2700,12)
    t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];N=len(rows);need(N==680 and L==len(ARMS)<=64,'size')
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    def bf(x):return t.from_numpy(x.copy()).view(t.bfloat16).cuda()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        prefix=np.load(paths.D/'prefix.npy',mmap_mode='r')
        states=[bf(prefix[i:i+8]) for i in range(0,N,8)]
        del prefix
        meta=[old.inputs(net,rows[i:i+8])[1:3] for i in range(0,N,8)]
        ends=[x[:,-1][None].expand(L,-1,-1).contiguous() for x in states]
        sheets=groups(locked)
        for l in range(28,40):
            check_write(d,2**30)
            with net.block(l) as layer:
                att=layer.self_attn;mlp=layer.mlp
                if l==34:
                    fields=dict(np.load(sent.D/'main_B34.npz'));ad=dict(np.load(sent.D/'main_address.npz'))
                    x=bf(ad['x']);pre0=bf(fields['post'])
                    G=mlp.gate_proj(x);U=mlp.up_proj(x);S=mlp.act_fn(G);Z=S*U
                    need(t.equal(Z,bf(fields['product'])) and t.equal(G[:,9998],bf(ad['gate']))
                         and t.equal(U[:,9998],bf(ad['up'])),'native')
                    def coef(v):
                        a,b0=v.float().reshape(2,85,2,2,-1).unbind(0)
                        x,y=a.unbind(1);u,w=b0.unbind(1)
                        return (x+y+u+w)/4,(x-y+u-w)/4,(x+y-u-w)/4,(x-y-u+w)/4
                    s0,se,sp,si=coef(S);u0,ue,up,ui=coef(U)
                    _,e,p,i=coef(Z)
                    F=dict(I=i,cross=se*up+sp*ue,up=s0*ui,gate=u0*si,entity=e,part=p)
                    np.savez(d/'parts.npz',**{k:old.bits(v[:,locked['select'].tolist()]) for k,v in
                        [('s',S),('g',G),('u',U),('z',Z)]})
                    signs=t.arange(N,device=x.device)
                    se0=1-2*((signs//2)%2);sp0=1-2*(signs//340)
                    which=(signs%340)//4*2+signs%2
                    dose=[]
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(8*j,8*j+8);raw=states[j];Y=ends[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<34:continue
                    if l==34:
                        bank=Z[ix,None,:].expand(-1,64,-1).contiguous()
                        for k,(name,kind) in enumerate(JOBS):
                            sign=se0 if kind=='entity' else sp0 if kind=='part' else se0*sp0
                            idx=sheets[name]
                            if isinstance(idx,np.ndarray):idx=idx.tolist()
                            h=bank[:,k+2]
                            dc=F[kind].reshape(170,-1)[which[ix]][:,idx]*sign[ix,None]
                            h[:,idx]=(h[:,idx].float()-dc).to(h.dtype)
                        M=mlp.down_proj(bank)
                        a0=M[:,:1].float();delta=M[:,2:2+len(JOBS)].float()-a0
                        R=M[:,2+len(JOBS):L]
                        R.copy_((a0+delta.roll(1,-1)).to(R.dtype))
                        dose.append(t.stack([delta.norm(dim=-1),(R.float()-a0).norm(dim=-1)],-1))
                        ends[j]=unpack(pre0[ix,None,:]+M)
                        need(t.equal(ends[j][0],states[j][:,-1]),'stream alignment')
                        continue
                    _,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,8):
                        end=min(L,beg+8);size=end-beg;cut=slice(beg,end)
                        def kv(z,y):
                            buf=z[None].expand(size,-1,-1,-1,-1).clone()
                            buf[:,:,:,-1]=y[cut]
                            return buf
                        a=kv(K,k1);v=kv(V,v1)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    pre=pack(Y)+att.o_proj(pack(heads))
                    ends[j]=unpack(pre+mlp(layer.post_attention_layernorm(pre)))
                if l==34:np.save(d/'dose.npy',t.cat(dose).cpu().numpy())
                if l>=34:
                    out=t.cat(ends,1).transpose(0,1).contiguous()
                    target=np.load(sent.D/f'main_hs{l+1:02d}.npy',mmap_mode='r')[:,-1]
                    need(all(np.array_equal(old.bits(out[:,r]),target) for r in [0,1]),'terminal '+str(l))
            log('B'+str(l),l-27,13)
        del states,ends
        np.save(d/'scores.npy',base.util.logits(t,net,out));log('done',13,13)

def coef(x):
    y=grid(x)
    return y.mean((1,2)),(y[:,:,0]-y[:,:,1]).mean(1),(y[:,0]-y[:,1]).mean(1),double(y)
def decom(f):
    a=np.load(D/'parts.npz');s0,se,sp,si=coef(f64(a['s']));u0,ue,up,ui=coef(f64(a['u']))
    z=double(grid(f64(a['z'])))
    pieces=dict(up=s0*ui,gate=u0*si,cross=se*up+sp*ue)
    pieces['rounding']=z-sum(pieces.values())
    need(np.max(abs(pieces['rounding']-double(grid(f64(a['z'])-f64(a['s'])*f64(a['u'])))))<1e-9,'product')
    out={}
    for group,n0 in [('unit',1),('select',128)]:
        val=lambda x:x[:,:,:n0].reshape(85,-1)
        out[group]={k:flow.alignment(val(v),val(z),f) for k,v in pieces.items()}
    return out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    f=fam(q);raw=np.load(D/'scores.npy');dose=np.load(D/'dose.npy')
    need(q==read(D/'questions.json') and np.isfinite(raw).all() and np.isfinite(dose).all(),'inputs')
    ref=np.load(sent.D/'main_base.npz')['scores']
    need(all(np.array_equal(raw[:,k,:15],ref[:,:15]) for k in [0,1]),'base')
    pick=b.color(raw.reshape(-1,16),q).reshape(680,L)
    C=center(raw);y=double(grid(C)).reshape(85,2,L,11).transpose(2,0,1,3).reshape(L,85,-1)
    W=y[0];proj=lambda x:flow.alignment(x,W,f)
    report=dict(parts=decom(f),effects={});stats=[]
    for j,key in enumerate(TAGS):
        i=j+2;r=i+len(TAGS)
        dose0=np.sqrt(np.sum(dose[:,j]**2,0,dtype=float))
        mass=float(dose0[1]/max(dose0[0],1e-15))
        net=proj(y[r]-y[i]);reduction=proj(W-y[i]);ctrl=proj(W-y[r])
        ok=.95<=mass<=1.05 and net[0]>.05 and net[1]>0
        changed=pick[:,i]!=pick[:,0]
        report['effects'][key]=dict(loss=reduction,control=ctrl,net=net,ratio=mass,passed=ok)
        stats.append(dict(key=key,dose=float(dose0[0]),ratio=mass,projection=reduction[0],control=ctrl[0],
            gain=net[0],lo=net[1],hi=net[2],passed=ok,changed=int(changed.sum()),flower=int(changed[:340].sum()),
            flip=int((changed&(pick[:,0]>=0)&(pick[:,i]>=0)).sum()),roll_changed=int((pick[:,r]!=pick[:,0]).sum())))
    test=report['effects']
    report['controls']={name:proj(y[ARMS.index(name+'_I')]-y[ARMS.index('select_I')]) for name in ['active','random']}
    report['fixed']=test['select_I']['passed'] and all(x[0]>.05 and x[1]>0 for x in report['controls'].values())
    report['multiply']={g:test[g+'_cross']['passed'] and report['parts'][g]['cross'][0]>.5
        and report['parts'][g]['cross'][1]>0 for g in ['unit','select']}
    tab=[dict(id=v['case_id'],noun=v['noun'],field=v['field'],color=pick[k].tolist()) for k,v in enumerate(q['cases'])]
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
