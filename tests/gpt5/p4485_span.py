"""Full name interventions with independent Q, K, V restorations."""
import p4485_forecast as fc
from p4485_forecast import *
from contextlib import ExitStack
ROOT=BASE/'span';D=ROOT/'local';PF=ROOT/'preflight.json'
EARLY=rt.EARLY
BR=['base','end','early','all','strong','wrong']
OPS=['free','q','k','v','kv','qkv','adjacent','roll','z','qkvz','off']
ARMS=['base','self','off']+[v+'_'+k for v in BR[1:] for k in OPS]
L=len(ARMS)
def loc(v,k='free'):return ARMS.index(v+'_'+k)
def design():
    return init(__file__,'span','浅层全物名与前后词片分别干预，查询端和键值端分别救援',
       '提前扰动物名全部词片后，查询端提供了单独恢复物名键值以外的物种颜色差异。',
       '沿用开发集名单算法，前段、末片、全段与强激活、等剂量错位对照，双头恢复及 9998 联合检验。',
       '680 exposed, E=B2..4 top128 per name token by frozen abs product * projected column norm from P4484. '
       'All vs equal-count abs activation times column norm, and shifted actual local deletion, match RMS .95..1.05. '
       'End must replay P4484 end scores first 15 and indices. Recompute cascade with terminal restorations '
       'at B28/H6 and B30/H5: clean Q, name K, V, KV, Q+KV, adjacent Q+KV and rotated Q+KV post-projection '
       'correction, four-cell off interaction with name values zeroed. Q+KV does not restore non-name KV. '
       'Suppressor specific if loss projection on A-B >.05 more than each control, lower>0 and dose matched. '
       'Route criterion recovery QKV vs roll and adjacent plus off interaction each >.05 lower>0, matched. '
       'Advance extra Q if recovery gain above KV >.05 lower>0 and above gain under both non-specific controls '
       'by >.05 lower>0. Report 9998 extra after QKV, interaction of end vs early, alias and adjacent effects. '
       '4000 bootstrap by family seed4475. No storage or identity claim from temporary interventions. 2700s, 1GiB.',
       cases(),dict(parent=ORIGIN[rt],arms=ARMS,early=EARLY),['p4485_forecast.py'],True,
       boundary='B2..4 all name tokens; terminal B28/H6 B30/H5 and controls, B34/9998, answer')
def prior():
    fc.prior();rt.prior();check(rt,*[f'block{l}.npz' for l in EARLY]);b.prior(rt)
def run(q,s):
    save(D/'questions.json',q)
    with threadpool_limits(limits=3):W=rt.weights()
    t,old,log=base.n.runner(D,2700,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];N=len(rows);need(N==680 and L<=64,'questions')
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    def bits(k,x):np.save(D/(k+'.npy'),old.bits(x))
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ids=t.arange(8,device='cuda')
        for i in range(0,N,8):
            batch=rows[i:i+8]
            x,mask,rot,pos=old.inputs(net,batch)
            reg=t.zeros((8,64),device='cuda',dtype=t.bool)
            for j,z in enumerate(batch):reg[j,[p0+64-len(z['ids']) for p0 in z['spans']['N']]]=True
            states.append([x]*len(BR));meta.append((mask,rot,pos[:,0],reg))
        source=t.tensor([0]*3+[i for i in range(1,len(BR)) for k in OPS],device='cuda')
        w=t.tensor(W,device='cuda',dtype=t.float32);endpoints=[]
        for l in range(40):
            check_write(D,2**30);keep={}
            def store(k,val):keep.setdefault(k,[]).append(val.contiguous().clone())
            with net.block(l) as layer:
                ml=layer.mlp;att=layer.self_attn
                if l in EARLY:
                    down=ml.down_proj.weight.float()
                    scale=t.stack([(down.T@w).norm(dim=1),down.norm(dim=0)])
                for j,(mask,rot,pos,reg) in enumerate(meta):
                    raw=states[j]
                    if l<2:
                        states[j]=[old.apply(layer,raw[0],mask,rot)]*len(BR)
                        continue
                    if l<28:
                        if l in EARLY:
                            endreg=t.arange(64,device='cuda')[None,:]==pos[:,None]
                            need((endreg&reg).sum().item()==8,'last')
                            subset=[None,endreg,reg&~endreg,reg,reg]
                            def collect(mod,args):
                                z=args[0][reg].float()
                                key=(z[:,None].abs()*scale[None]).topk(128,dim=-1).indices
                                lookup=t.zeros((8,64,2,128),device='cuda',dtype=t.long)
                                lookup[reg]=key
                                store('index',lookup[reg][:,0].short())
                                memo['idx']=lookup
                            memo={}
                            hook=ml.down_proj.register_forward_pre_hook(collect)
                            try:out=[old.apply(layer,raw[0],mask,rot)]
                            finally:hook.remove()
                            def suppress(mod,args):
                                mask0=subset[a]
                                z=args[0];v=z[mask0]
                                memo['before']=v.clone()
                                v.scatter_(1,memo['idx'][mask0][:,int(a==4)],0.)
                                z[mask0]=v
                            def compare(mod,args,val):
                                z=args[0].clone();z[reg]=memo['before']
                                oldv=t.nn.functional.linear(z,mod.weight,mod.bias)[reg].float()
                                memo[a]=val[reg].float()-oldv
                            for a in (1,2,3,4):
                                with ExitStack() as ctx:
                                    ctx.enter_context(ml.down_proj.register_forward_pre_hook(suppress))
                                    if a>=3:ctx.enter_context(ml.down_proj.register_forward_hook(compare))
                                    out.append(old.apply(layer,raw[a],mask,rot))
                            def roll(mod,args,val):
                                x=val[reg].float();val[reg]=(x+memo[3].roll(1,-1)).to(val.dtype)
                                store('dose',t.stack([memo[3].norm(dim=-1),memo[4].norm(dim=-1),
                                    (val[reg].float()-x).norm(dim=-1)],1))
                            hook=ml.down_proj.register_forward_hook(roll)
                            try:out.append(old.apply(layer,raw[5],mask,rot))
                            finally:hook.remove()
                            states[j]=out
                        else:states[j]=[old.apply(layer,x,mask,rot) for x in raw]
                        if l==14:
                            x=t.stack([y[ids,pos] for y in states[j]],1)
                            store('natural',x[:,0])
                            store('direct',x.float()@w)
                        if l==27:endpoints.append(t.stack([z[:,-1] for z in states[j]])[source])
                        continue
                    Y=endpoints[j]
                    if l<39:states[j]=[old.apply(layer,x,mask,rot) for x in raw]
                    preq=[net.qkv(layer,x,rot)[1:] for x in raw]
                    K,V=[t.stack(x) for x in zip(*preq)]
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    if l in HEAD:
                        q1=q1.contiguous()
                        for a,k in enumerate(ARMS):
                            mode=k.split('_')[-1];h=HEAD[l]+int(mode=='adjacent')
                            if mode in ('q','qkv','adjacent','qkvz'):q1[a,:,h]=q1[0,:,h]
                    pieces=[]
                    for beg in range(0,L,6):
                        end=min(L,beg+6);size=end-beg;cut=slice(beg,end)
                        def kv(z,y,kind):
                            buf=z[source[cut]]
                            buf[:,:,:,-1]=y[cut]
                            if l in HEAD:
                                for rr,k in enumerate(ARMS[cut]):
                                    mode=k.split('_')[-1]
                                    h=HEAD[l]+int(mode=='adjacent')
                                    dest=buf[rr,:,h]
                                    if mode in (kind,'kv','qkv','qkvz','adjacent'):
                                        dest.copy_(t.where(reg[:,:,None],z[0,:,h],dest))
                                    elif mode=='off' and kind=='v':dest.masked_fill_(reg[:,:,None],0.)
                            return buf
                        Bk=kv(K,k1,'k');Bv=kv(V,v1,'v')
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,Bk.flatten(0,1),Bv.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del Bk,Bv,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        h=HEAD[l];sl=slice(h*128,(h+1)*128)
                        store('heads',heads[[0,1]+[loc(g,k) for g in ['all'] for k in ['free','q','kv','qkv']],:,sl].transpose(0,1))
                    O=att.o_proj(pack(heads))
                    def rotate(M,start,dest,arm,kind):
                        x=M[:,arm];orig=x.float()
                        delta=M[:,dest].float()-M[:,start].float()
                        x.copy_((orig+delta.roll(1,-1)).to(x.dtype))
                        store(kind,t.stack([delta.norm(dim=1),(x.float()-orig).norm(dim=1)],1))
                    if l in HEAD:
                        for g in BR[1:]:rotate(O,loc(g),loc(g,'qkv'),loc(g,'roll'),g+'dose')
                    pre=pack(Y)+O
                    mid=layer.post_attention_layernorm(pre)
                    if l==34:
                        G=ml.gate_proj(mid);U=ml.up_proj(mid);z=ml.act_fn(G)*U
                        store('gate',G[:,:L,9998]);store('up',U[:,:L,9998]);store('natural',z[:,:L,9998])
                        for g in BR[1:]:
                            for k in ['z','qkvz']:z[:,loc(g,k),9998]=z[:,0,9998]
                        M=ml.down_proj(z)

                    else:M=ml(mid)
                    endpoints[j]=unpack(pre+M)
                    if l<39:need(t.equal(endpoints[j][0],states[j][0][:,-1]),'base trajectory')
                if keep:
                    data={}
                    for k,v in keep.items():
                        z0=t.cat(v)
                        if l==14 and k=='natural':
                            need(np.array_equal(old.bits(z0),np.tile(np.load(pr.D/'main_name.npy')[0],(2,1))),'hs15')
                            continue
                        data[k]=z0.cpu().numpy() if k.endswith('dose') or k in ['index','direct'] else old.bits(z0)
                    np.savez(D/f'block{l}.npz',**data)
            if l%2:log('B'+str(l),l+1,41)
        out=t.cat(endpoints,1).transpose(0,1).contiguous()
        np.save(D/'scores.npy',base.util.logits(t,net,out));log('done',41,41)


def dir0(x):return np.stack([(v[:,:,0]-v[:,:,1]).reshape(2,85,-1).transpose(1,0,2).reshape(85,-1)
    for v in x.transpose(1,0,2).reshape(L,2,85,2,2,-1)])
def assess(y,f):
    w=y[0];proj=lambda x:flow.alignment(x,w,f)
    high=lambda u:u[0]>.05 and u[1]>0
    gain={k:proj(y[loc(k)]-y[loc('all')]) for k in ['strong','wrong']}
    out=dict(gain=gain,specific=all(high(u) for u in gain.values()))
    out['overlap']=proj(w-y[loc('end')]-y[loc('early')]+y[loc('all')])
    Dq={}
    for k in BR[1:]:
        i=loc(k);delta=w-y[i]
        effect=lambda a:flow.alignment(a,delta,f)
        shift={z:effect(y[loc(k,z)]-y[i]) for z in OPS}
        J=effect(delta-(y[2]-y[loc(k,'off')]))
        extra={z:effect(y[loc(k,'qkv')]-y[loc(k,z)]) for z in ['roll','adjacent']}
        inc=y[loc(k,'qkv')]-y[loc(k,'kv')]
        Dq[k]=((inc*delta).sum(1),(delta**2).sum(1))
        out[k]=dict(loss=proj(delta),interaction=J,restore=shift,net=extra,
            primary=high(J) and all(high(t) for t in extra.values()),
            q_extra=effect(inc),z_extra=effect(y[loc(k,'qkvz')]-y[loc(k,'qkv')]))
    def difference(u,v):
        _,g=np.unique(f,return_inverse=True);G=g.max()+1
        ind=np.random.default_rng(4475).integers(G,size=(4000,G))
        total=lambda x:np.bincount(g,weights=x)[ind].sum(1)
        sample=lambda k:total(Dq[k][0])/np.maximum(1e-12,total(Dq[k][1]))
        return [out[u]['q_extra'][0]-out[v]['q_extra'][0],*np.quantile(sample(u)-sample(v),[.025,.975]).tolist()]
    out['qnet']={k:difference('all',k) for k in ('wrong','strong')}
    out['specific_q']=all(high(v) for v in [*out['qnet'].values(),out['all']['q_extra']])
    return out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw=np.load(D/'scores.npy');old=np.load(rt.D/'scores.npy')
    z=np.load(D/'block34.npz')['natural']
    need(q==read(D/'questions.json') and np.array_equal(raw[:,0],raw[:,1]) and np.isfinite(raw).all(),'self')
    for i,j in [(0,0),(2,2)]+[(loc('end',k),rt.loc('target',k)) for k in ['free','k','v','kv','z','off']]:
        need(np.array_equal(raw[:,i,:15],old[:,j,:15]),'end parity '+str(i))
    n=np.array([len(v['spans']['N']) for v in q['cases']]);last=n.cumsum()-1
    dose={}
    for l in EARLY:
        d=np.load(D/f'block{l}.npz')
        x=d['index'];need(np.array_equal(x[last],np.load(rt.D/f'block{l}.npz')['index'][:,0]),'index')
        need(len(x)==n.sum() and np.array_equal(*np.split(x,2)),'part')
        dose[str(l)]=rt.normratio(d['dose'])
    for l in HEAD:
        d=np.load(D/f'block{l}.npz')
        need(np.array_equal(d['heads'][:,0],np.load(pr.D/'main_raw.npz')[str(l)][:680]),'head')
        for g in BR[1:]:dose[g+str(l)]=rt.normratio(d[g+'dose'])
    need(np.array_equal(z[:,0],np.load(pr.D/'main_raw.npz')['z'][:680]),'unit')
    f=prev.fam(q);pick=b.color(raw.reshape(-1,16),q).reshape(680,L)
    y=dir0(center(raw));u=dir0(f64(z)[:,:,None])
    out=dict(color=assess(y,f),unit=assess(u,f),dose=dose,tokens=int(n.sum()))
    matched=lambda v:all(.95<=dose[k]<=1.05 for k in v)
    out.update(specific=out['color']['specific'] and matched(map(str,EARLY)),
        route=out['color']['all']['primary'] and matched(['all'+str(l) for l in HEAD]),
        extra=out['color']['specific_q'] and matched(map(str,EARLY)))
    stats=[]
    valid=np.array([i<340 and v['gold']==pick[i,0] for i,v in enumerate(q['cases'])])
    for j,arm in enumerate(ARMS):
        flip=pick[:,0]!=pick[:,j]
        group=arm.split('_')[0];ref=loc(group) if group in BR[1:] else 0
        loss=flow.alignment(y[0]-y[j],y[0],f)
        stats.append(dict(arm=arm,projection=loss[0],lo=loss[1],hi=loss[2],changed=int(flip.sum()),
            color_flip=int((flip&(pick[:,0]>=0)&(pick[:,j]>=0)).sum()),loss=int((flip&valid).sum()),
            saved=int((valid&~flip&(pick[:,ref]!=pick[:,0])).sum()),new=int((valid&flip&(pick[:,ref]==pick[:,0])).sum())))
    tab=[dict(id=v['case_id'],noun=v['noun'],field=v['field'],color=pick[i].tolist()) for i,v in enumerate(q['cases'])]
    return out,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
