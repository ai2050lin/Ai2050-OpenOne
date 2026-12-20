"""Name-end native deletion followed by controlled restoration of terminal reading paths."""
import p4484_prefix as pr
from p4484_map import *
from contextlib import ExitStack
ROOT=BASE/'route';D=ROOT/'local';PF=ROOT/'preflight.json'
REF0='66dd756a484d7d1644593c96684168b857ed589cf8ad3f7839bad83a8d9c275d'
EARLY=[2,3,4]
BR=['base','target','strong','wrong']
OPS=['free','k','v','kv','adjacent','roll','z','zr','kvz','off']
ARMS=['base','self','off']+[v+'_'+k for v in BR[1:] for k in OPS]
L=len(ARMS)
def loc(v,k='free'):return ARMS.index(v+'_'+k)
RULE=('Follow-up on new record (neutral) frame only, all 680. Candidate window B2..4 from disjoint map '
 'three-block slope diagnostic, selected hs15 itself underpowered. At last name token delete 128 native '
 'MLP products each selected by natural |z| times norm of down column projected on old normalized dyad '
 'ridge weights predicting centered colors, without labels at execution. Control |z| times column norm. '
 'Additional control apply rotated actual target local deletion delta under its own running context. '
 'Matched impact dose [.95,1.05] relative L2 aggregated. Recompute full sequence. Primary specific if projected '
 'loss in A vs B color contrasts >.05 above both wrong and strong, lower>0 (energy reported separately). '
 'From B28/H6 and B30/H5 final token only restore natural name K, V, KV separately, adjacent KV, and equal '
 'energy rotated correction, or zero name V both with/without intervention. Primary conditional route if '
 'combined KV recovery >.05 above roll and adjacent, and four-cell off interaction >.05, all lower>0. '
 'B34 9998 restoration vs rotation and added after KV secondary. Bootstrap families 4000 seed4475. '
 'Native bit replay hs15, scores first 15, two heads, 9998, base/self; NP matched masks. 2700s GPU, disk 1GiB.')
def design():
    q=pr.build();q=dict(q,cases=[v for v in q['cases'] if v['stage']=='main' and v['frame']=='record'])
    return init(__file__,'route','浅层原生单元抑制和末位读入的交叉干预',
        '异科预报方向可识别影响物种差异的早层单元，影响部分经物名键值和 9998 传递。',
        '等数量强激活与等强错位对照，分开读入键、值、相邻头、四格阻断与晚层恢复。',RULE,q,
        dict(parent=REF0,arms=ARMS,early=EARLY),['p4484_map.py','p4484_align.py','p4484_prefix.py'],
        True,boundary='Last noun at B2..4 and hs15; terminal keys/values, 9998, color')
def prior():
    b.prior(pr);pr.prior()
    need(file_sha(pr.D/'index.json')==REF0 and read(pr.a.D/'conclusion.json')['start']==2,'prefix')
def weights():
    v,f=layout();x=unit(diff(input0(pr.K,v)[:47]));y=targets()['color'][:94].reshape(94,-1)
    return x.T@np.linalg.solve(x@x.T+np.eye(94)*.25,y)
def run(q,s):
    save(D/'questions.json',q)
    with threadpool_limits(limits=3):W=weights()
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
            states.append([x]*4);meta.append((mask,rot,pos[:,0],reg))
        source=t.tensor([0]*3+[i for i in range(1,4) for k in OPS],device='cuda')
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
                        states[j]=[old.apply(layer,raw[0],mask,rot)]*4
                        continue
                    if l<28:
                        if l in EARLY:
                            def collect(mod,args):
                                z=args[0][ids,pos].float()
                                key=(z[:,None].abs()*scale[None]).topk(128,dim=-1).indices
                                store('index',key.short())
                                memo['idx']=key
                            memo={}
                            hook=ml.down_proj.register_forward_pre_hook(collect)
                            try:out=[old.apply(layer,raw[0],mask,rot)]
                            finally:hook.remove()
                            def suppress(mod,args):
                                z=args[0];v=z[ids,pos];orig=v.clone()
                                v.scatter_(1,memo['idx'][:,a-1],0.)
                                memo['before']=orig;z[ids,pos]=v
                            def compare(mod,args,val):
                                z=args[0].clone();z[ids,pos]=memo['before']
                                oldv=t.nn.functional.linear(z,mod.weight,mod.bias)[ids,pos].float()
                                delta=val[ids,pos].float()-oldv
                                memo[a]=delta
                            for a in (1,2):
                                with ExitStack() as ctx:
                                    ctx.enter_context(ml.down_proj.register_forward_pre_hook(suppress))
                                    ctx.enter_context(ml.down_proj.register_forward_hook(compare))
                                    out.append(old.apply(layer,raw[a],mask,rot))
                            def roll(mod,args,val):
                                x=val[ids,pos].float();val[ids,pos]=(x+memo[1].roll(1,-1)).to(val.dtype)
                                store('dose',t.stack([memo[1].norm(dim=-1),memo[2].norm(dim=-1),
                                    (val[ids,pos].float()-x).norm(dim=-1)],1))
                            hook=ml.down_proj.register_forward_hook(roll)
                            try:out.append(old.apply(layer,raw[3],mask,rot))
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
                                    if mode in (kind,'kv','kvz','adjacent'):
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
                        store('heads',heads[[0,1]+[loc(g,k) for g in BR[1:] for k in ['free','k','v','kv']],:,sl].transpose(0,1))
                    O=att.o_proj(pack(heads))
                    def rotate(M,start,dest,arm,kind):
                        x=M[:,arm];orig=x.float()
                        delta=M[:,dest].float()-M[:,start].float()
                        x.copy_((orig+delta.roll(1,-1)).to(x.dtype))
                        store(kind,t.stack([delta.norm(dim=1),(x.float()-orig).norm(dim=1)],1))
                    if l in HEAD:
                        for g in BR[1:]:rotate(O,loc(g),loc(g,'kv'),loc(g,'roll'),g+'dose')
                    pre=pack(Y)+O
                    mid=layer.post_attention_layernorm(pre)
                    if l==34:
                        G=ml.gate_proj(mid);U=ml.up_proj(mid);z=ml.act_fn(G)*U
                        store('gate',G[:,:L,9998]);store('up',U[:,:L,9998]);store('natural',z[:,:L,9998])
                        for g in BR[1:]:
                            for k in ['z','kvz']:z[:,loc(g,k),9998]=z[:,0,9998]
                        M=ml.down_proj(z)
                        for g in BR[1:]:rotate(M,loc(g),loc(g,'z'),loc(g,'zr'),g+'dose')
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

def direction(X):
    v=X.reshape(2,85,2,2,L,-1)
    return (v[:,:,0]-v[:,:,1]).transpose(3,1,0,2,4).reshape(L,85,-1)
def normratio(v):
    d=np.square(v.astype(float)).sum(0)
    return float(np.sqrt(d[-1]/max(d[0],1e-16)))
def eval_effect(y,f):
    w=y[0];proj=lambda x:flow.alignment(x,w,f)
    high=lambda x:x[0]>.05 and x[1]>0
    gain={k:proj(y[loc(k)]-y[loc('target')]) for k in ['strong','wrong']}
    out=dict(gain=gain,specific=all(high(u) for u in gain.values()))
    for k in BR[1:]:
        i=loc(k);delta=w-y[i]
        effect=lambda a:flow.alignment(a,delta,f)
        shift={z:effect(y[loc(k,z)]-y[i]) for z in OPS}
        J=effect(delta-(y[2]-y[loc(k,'off')]))
        extra={z:effect(y[loc(k,'kv')]-y[loc(k,z)]) for z in ['roll','adjacent']}
        out[k]=dict(loss=proj(delta),interaction=J,restore=shift,net=extra,
            primary=high(J) and all(high(t) for t in extra.values()),
            znet=effect(y[loc(k,'z')]-y[loc(k,'zr')]),
            increment=effect(y[loc(k,'kvz')]-y[loc(k,'kv')]))
    return out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(q==read(D/'questions.json'),'questions')
    rows=q['cases'];raw=np.load(D/'scores.npy');ref=dict(np.load(pr.D/'main_raw.npz'))
    b34=dict(np.load(D/'block34.npz'))
    need(np.isfinite(raw).all() and np.array_equal(raw[:,0],raw[:,1]),'finite/self')
    for i in [0,1]:
        need(np.array_equal(raw[:,i,:15],ref['scores'][:680,:15]),'baseline')
        for k in ['gate','up','z']:
            need(np.array_equal(b34['natural' if k=='z' else k][:,i],ref[k][:680]),k)
        for l in HEAD:
            need(np.array_equal(np.load(D/f'block{l}.npz')['heads'][:,i],ref[str(l)][:680]),'heads')
    detail={};overlap={}
    for l in EARLY:
        f0=np.load(D/f'block{l}.npz')
        z=f0['index']
        need(np.array_equal(z[:340],z[340:]) and z.min()>=0 and z.max()<17408,'matched')
        detail['B'+str(l)]=normratio(f0['dose'])
        overlap[str(l)]=float(np.mean([len(set(a0)&set(a1)) for a0,a1 in z[:340]]))
    for l in [28,30,34]:
        a0=np.load(D/f'block{l}.npz')
        for g in BR[1:]:detail[g+str(l)]=normratio(a0[g+'dose'])
    f=prev.fam(q);pick=b.color(raw.reshape(-1,16),q).reshape(680,L);y=direction(center(raw))
    w=direction(f64(b34['natural'])[:,:,None])
    rep=dict(color=eval_effect(y,f),unit=eval_effect(w,f),dose=detail,overlap=overlap)
    rep['early_matched']=all(.95<=detail['B'+str(l)]<=1.05 for l in EARLY)
    rep['late_matched']=all(.95<=detail['target'+str(l)]<=1.05 for l in HEAD)
    rep['early_pass']=rep['color']['specific'] and rep['early_matched']
    rep['route_pass']=rep['color']['target']['primary'] and rep['late_matched']
    stats=[]
    for j,arm in enumerate(ARMS):
        flip=pick[:,0]!=pick[:,j]
        loss=flow.alignment(y[0]-y[j],y[0],f)
        stats.append(dict(arm=arm,projection=loss[0],lo=loss[1],hi=loss[2],changed=int(flip.sum()),
            color_flip=int((flip&(pick[:,0]>=0)&(pick[:,j]>=0)).sum()),R=R(y[0],y[j])))
    tab=[dict(id=v['case_id'],noun=v['noun'],field=v['field'],color=pick[i].tolist()) for i,v in enumerate(rows)]
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
