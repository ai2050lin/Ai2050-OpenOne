"""True upstream MLP event and its direct transport to the fixed terminal name V branches."""
from p4489_small import *
import p4489_rank as rank,p4489_effect as effect
ROOT=BASE/'upstream';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='cf9b7c452fcb0e58f1821eaf01e5b125bf1d2fafac054653969c9e45bc13a5d2'
WINDOWS=[(5,13),(20,28)]
ARMS=['base','self','v']+[f'{k}{l}' for l,r in WINDOWS for k in ['live','wrong','linear','norm','roll','only28','only30']]
L=len(ARMS);idx=ARMS.index
def prior():effect.prior();checkmod(effect,PAR)
def design():
    return protocol(__file__,'upstream','从物名位置实际扰动 MLP 写入，比较直达和重算的内容效应',
        '早段 MLP 对 V 的因果效应需后续重算，靠近读入的 MLP 更接近直接传递。',
        '保留干净路径，物名位置每次减去一半干净 MLP 输出相对开发均值的偏差。重算至两头，只有改变后的物名 V 进入答案路径。',
        'Exposed. B5..12 and B20..27 at all name tokens, matched eight blocks. Native MLP output minus '
        '.5*(clean MLP output - dev ordinal mean), BF16, in a live branch. Repeat with same per-token '
        'delta rolled by one residual coordinate. Preserve actual amount and compare against accumulating '
        'same nominal subtractions linearly to clean residual with frozen or recomputed RMS. Pin non-name, '
        'terminal QK and adjacent head to clean at two specified heads only, propagate all remaining answer '
        'modules. Reference P4488 name-V intervention. On both panels, direct renorm R>.1 gain>=.05 '
        'lower>0 vs zero and rotated estimate on single and crossed score changes to predict live effects. '
        'Later advantage if paired improvement >=.1 lower>0 on both. For source evidence live projection '
        'on P4488 effect >=.05 lower>0 above rolled by .05 lower>0 (both contrasts), dose .95..1.05. '
        'Original exact through first 15, head V exact, inactive prefix parity. 4000 family resamples '
        'seed4475. CUDA 2700s, 72 MiB disk.',
        dict(parent=PAR,arms=ARMS,alpha=.5),['p4489_rank.py','p4489_effect.py'],True)
def binmap(q):
    p,n=al.parts(q)
    dev=np.flatnonzero((p==0)&(np.arange(TOTAL)<DEV))
    i0,j0=np.where(np.arange(10)<n[dev,None])
    B=np.zeros((100,len(i0)),np.float32)
    for L0 in range(1,11):
        x=np.arange(L0)[None,:]/L0;y=j0[:,None]/n[dev[i0],None]
        B[(L0-1)*10:(L0-1)*10+L0]=(np.maximum(0,np.minimum(x+1/L0,y+1/n[dev[i0],None])-np.maximum(x,y))*L0/len(dev)).T
    need(np.allclose(B[B.sum(1)>0].sum(1),1),'bins')
    return B
def branch(t,old,layer,l,states,meta,labels,inc,shadows,store,mat,devpos,positions,devcnt):
    active=next((i for i,(a,b) in enumerate(WINDOWS) if a<=l<b),None)
    mids=[]
    def grab(_,args,out):mids.append(out)
    with layer.mlp.register_forward_hook(grab):
        for j,(mask,rot) in enumerate(meta):
            states[j]=old.apply(layer,states[j],mask,rot)
    if active is not None:
        mu=mat@t.cat(mids[:devcnt])[devpos].float()
        dose=[]
    for k,arr in enumerate(shadows):
        for j,(mask,rot) in enumerate(meta[devcnt:]):
            if active is None:
                arr[j]=old.apply(layer,arr[j],mask,rot)
                continue
            r,c,b=positions[j]
            take=(r//4==active)
            a=r[take];h0=c[take];slots=b[take]
            d=.5*(mids[j+devcnt][a,h0].float()-mu[slots])
            if k:d=d.roll(1,-1)
            else:inc[j][take]+=d
            def alter(_,args,out):
                ori=out[a,h0].float()
                out[a,h0]=(ori-d).to(out.dtype)
                dose.append((ori-out[a,h0].float()).square().sum())
            with layer.mlp.register_forward_hook(alter):arr[j]=old.apply(layer,arr[j],mask,rot)
    if active is not None:store('dose',t.stack(dose).reshape(2,-1).T)
def write_values(t,net,layer,l,states,shadows,inc,roles,q,devcnt):
    a=layer.self_attn;ln=layer.input_layernorm;h=HEAD[l]//net.G
    sl=slice(128*h,128*h+128)
    w,_,v,_,m,_,_=packet(l,q)
    natural=t.tensor(v[DEV:],device='cuda',dtype=t.float32)
    scale=t.tensor(w[DEV:,0]*m[DEV:,:1],device='cuda',dtype=t.float32)
    r,c=t.where(roles==2);pos=(roles==2).cumsum(1)[r,c]-1
    def pick(ls):return t.cat(ls)[r,c]
    x=pick(states[devcnt:]);dx=t.cat(inc)
    def val(x):
        groups=[]
        for v0 in x.split(512):
            pad=t.nn.functional.pad(v0,(0,0,0,512-len(v0))).view(8,64,5120)
            groups.append(a.v_proj(ln(pad)).view(512,-1)[:len(v0),sl].float().contiguous())
        return t.cat(groups)
    base=val(x);need(t.equal(base,natural[r,pos]),'natural V')
    resp=[base-val(pick(v0)) for v0 in shadows]
    norm=t.rsqrt(x.float().square().mean(1,keepdim=True)+ln.variance_epsilon)
    linear=((dx*norm)*ln.weight.float())@a.v_proj.weight[sl].float().T
    resp.extend([linear,base-val((x.float()-dx).to(x.dtype))])
    rows=t.arange(2*HOLD,device='cuda')
    outgoing={}
    for j,(left,_) in enumerate(WINDOWS):
        src=(rows//8)*8+rows%4+4*j
        for key,y in zip(['live','wrong','linear','norm'],resp):
            temp=t.zeros_like(natural);temp[r,pos]=y
            outgoing[key+str(left)]=(scale[:,:,None]*temp[src]).sum(1)
        out=outgoing['live'+str(left)]
        outgoing['roll'+str(left)]=outgoing['norm'+str(left)].roll(1,-1)
        for pos0 in HEAD:outgoing['only'+str(pos0)+str(left)]=out if pos0==l else out*0
    return t.stack([outgoing[k] for k in ARMS[3:]])
@threadpool_limits.wrap(limits=3)
def run(q,s):
    save(D/'source.json',dict(reference=REF,grid=digest(q)))
    t,old,log=runner(D);rows=q['cases']
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[];devcnt=DEV//8
        labels=t.tensor(paths.role(rows),device='cuda');reg=labels[DEV:]
        for i in range(0,TOTAL,8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        mat=t.tensor(binmap(q),device='cuda')
        devpos=t.where((labels[:DEV]==2)&(t.arange(DEV,device='cuda')[:,None]%8<4))
        positions=[];inc=[]
        for lab in reg.split(8):
            r,c=t.where(lab==2)
            bins=(lab==2).cumsum(1)[r,c]-1+10*((lab==2).sum(1)[r]-1)
            positions.append((r,c,bins))
            inc.append(t.zeros((len(r),5120),device='cuda'))
        shadows=[]
        for l in range(40):
            disk(D);keep={}
            def store(k,v):keep.setdefault(k,[]).append(v.contiguous().clone())
            with net.block(l) as layer:
                ml=layer.mlp;att=layer.self_attn
                if l<28:
                    if l==5:shadows=[[x.clone() for x in states[devcnt:]] for _ in range(2)]
                    if l==20:
                        for j,x in enumerate(states[devcnt:]):
                            for seq in shadows:need(t.equal(seq[j][4:],x[4:]),'inactive')
                    branch(t,old,layer,l,states,meta,labels,inc,shadows,store,mat,devpos,positions,devcnt)
                    if keep:np.save(D/f'dose{l}.npy',t.cat(keep['dose']).cpu().numpy())
                    if l==27:ends=[x[:,-1][None].expand(L,-1,-1).contiguous() for x in states[devcnt:]]
                    if l%2:log('B'+str(l),l+1,41)
                    continue
                if l in HEAD:
                    factors=fact.prepared(q,l,t)
                    d=write_values(t,net,layer,l,states,shadows,inc,reg,q,devcnt)
                    np.save(D/f'd{l}.npy',d.cpu().numpy())
                if l<30:
                    for seq in shadows:
                        for i,(mask,rot) in enumerate(meta[devcnt:]):
                            seq[i]=old.apply(layer,seq[i],mask,rot)
                elif l==30:shadows.clear();inc.clear()
                for j,(mask,rot) in enumerate(meta[devcnt:]):
                    ix=slice(j*8,8*j+8);raw=states[j+devcnt]
                    if l<39:states[j+devcnt]=old.apply(layer,raw,mask,rot)
                    Y=ends[j]
                    Q,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,6):
                        end=min(L,beg+6);size=end-beg;cut=slice(beg,end)
                        def kv(z,y):
                            buf=z[None].expand(size,-1,-1,-1,-1).clone()
                            buf[:,:,:,-1]=y[cut];return buf
                        a=kv(K,k1);v=kv(V,v1)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        h0=HEAD[l];sl=slice(h0*128,(h0+1)*128);adj=slice((h0+1)*128,(h0+2)*128)
                        tmp=heads[0:1].expand(fact.L,-1,-1).clone()
                        fact.intervene(t,tmp,l,ix,factors,K,V,Q,att,reg[ix],lambda *a:None)
                        H=heads[0,:,sl].float()
                        heads[1:,:,adj]=heads[0,:,adj].clone()
                        heads[1,:,sl]=H;heads[2,:,sl]=tmp[fact.idx('v'),:,sl]
                        heads[3:,:,sl]=H-d[:,ix]
                        store('dose',(heads[:,:,sl].float()-H).square().sum(2).T)
                    pre0=pack(Y)+att.o_proj(pack(heads))
                    mid=layer.post_attention_layernorm(pre0)
                    if l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        store('z',z[:,:L,9998]);M=ml.down_proj(z)
                    else:M=ml(mid)
                    ends[j]=unpack(pre0+M)
                    if l<39:need(t.equal(ends[j][0],states[j+devcnt][:,-1]),'base')
                if keep:np.savez(D/f'b{l}.npz',**{k:old.bits(t.cat(v)) if k=='z' else t.cat(v).cpu().numpy() for k,v in keep.items()})
            if l%3==0 or l>=27:log('B'+str(l),l+1,41)
        out=t.cat(ends,1).transpose(0,1).contiguous()
        np.save(D/'scores.npy',base.util.logits(t,net,out));log('done',41,41)
def improvement(a,b,f):
    def loss(x):return (flat(x)**2).sum(1)
    ea,da,eb,db=loss(a[0]-a[1]),loss(a[0]),loss(b[0]-b[1]),loss(b[0])
    def draws(x):
        names,iv=np.unique(f,return_inverse=True)
        inds=np.random.default_rng(4475).integers(len(names),size=(4000,len(names)))
        return np.bincount(iv,weights=x)[inds].sum(1)
    v=draws(ea)/draws(da)-draws(eb)/draws(db)
    return [float(ea.sum()/da.sum()-eb.sum()/db.sum()),*np.quantile(v,[.025,.975]).tolist()]
def score(q,s,first):
    raw=np.load(D/'scores.npy');orig=np.load(fact.D/'scores.npy')
    for k in ['base','self','v']:need(np.array_equal(raw[:,idx(k),:15],orig[:,fact.idx(k),:15]),'replay')
    y=center(raw);f=fam(q);votes=b.color(raw.reshape(-1,16),q).reshape(-1,L)
    answer={};tab=[];summary=[]
    d=np.concatenate([np.load(D/f'd{l}.npy').astype(float) for l in HEAD],axis=2)
    for i,name in enumerate(['card','profile']):
        ix=slice(i*HOLD,(i+1)*HOLD)
        v={k:y[ix,0]-y[ix,j] for j,k in enumerate(ARMS)}
        r={};answer[name]=r;comp=[]
        for l,end in WINDOWS:
            suffix=str(l);u={k:v[k+suffix] for k in ['live','linear','norm','roll','wrong','only28','only30']}
            p0=lambda k:d[idx(k+suffix)-3,ix]
            doses=sum(np.load(D/f'dose{a}.npy').astype(float) for a in range(l,end))[i*85:(i+1)*85].sum(0)
            ds=float((doses[1]/doses[0])**.5)
            truth=u['live'];comp.append((truth,u['norm']))
            cand={k:stats(truth,u[k],v['base'],f) for k in ['linear','norm','wrong','only28','only30']}
            vnorm=stats(p0('live'),p0('norm'),p0('roll'),f)
            ctrl=stats(truth,u['norm'],u['roll'],f)
            root=projection(v['v'],truth,f);net=projection(v['v'],truth-u['wrong'],f)
            r[suffix]=dict(dose=ds,versus_zero=cand,ctrl=ctrl,V=vnorm,projection=root,net=net,
                direct=all(x['passed'] for p in [ctrl,cand['norm']] for x in p.values()),
                support=.95<=ds<=1.05 and all(x[0]>=.05 and x[1]>0 for p in [root,net] for x in p.values()))
        r['advantage']={mode:improvement(*[tuple(fn(x) for x in z) for z in comp],f)
                        for mode,fn in [('record',lambda x:x),('interaction',cross)]}
        for j,k in enumerate(ARMS):
            s0=stats(v['v'],v[k],v['base'],f)
            summary.append(dict(frame=name,arm=k,changed=int((votes[ix,j]!=votes[ix,0]).sum()),record=s0['record']['R'][0],
                                interaction=s0['interaction']['R'][0]))
    for i,row in enumerate(q['cases'][DEV:]):
        tab.append(dict(case=row['case_id'],noun=row['noun'],part=row['field'],**{k:int(votes[i,j]) for j,k in enumerate(ARMS)}))
    return answer,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
