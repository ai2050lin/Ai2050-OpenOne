"""Symmetric per-token relative-dose check, natural context, terminal name V path only."""
from p4489_small import *
import p4489_rank as rank,p4489_effect as effect,p4489_upstream as prev
ROOT=BASE/'symmetric';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='f28765da8682fba021a52e98c7450429bd5cc532f61fed92aa449715da4b55d1'
WINDOWS=prev.WINDOWS;binmap=prev.binmap;RHO=.02
KINDS=['live','wrong','direct','only28','only30']
ARMS=['base','self','v']+[k+str(l)+sign for l,r in WINDOWS for k in KINDS for sign in ['-','+']]
L=len(ARMS);idx=ARMS.index
def prior():prev.prior();checkmod(prev,PAR)
def design():
    return protocol(__file__,'symmetric','等相对强度正反检验物名 MLP 到双头内容路径',
       '配平每一物名词片的扰动幅度后，B5–12 相对错位的特异投影仍强于 B20–27。',
       '在每词片上以干净 MLP 写入前残差范数的百分之二，正反扰动同一方向和错位方向。只放行物名 V 变化，分别核对单问及同属双差。',
       'Follow-up to unbalanced window perturbations. Same P4488 records. Normalize clean deviation from '
       'dev bin mean to 2% of clean post-attention residual norm at each token and block. Two signs, cyclic '
       'roll control, clean terminal queries and only V relay, BF16 RMS within [.95,1.05] of requested '
       'including signed controls. Primary change (Yplus-Yminus)/2 projected on P4488 content effect. '
       'Early minus rolled >=.02 and early net minus late net >=.02, both family lower>0, both '
       'single and interaction in both frames. Direct normalized accumulated path and nonlinearity '
       'diagnostic. Full selection fixed before run, no threshold search. 4000 family draws seed4475. '
       'CUDA 2700s 72MiB. No inference of storage or independent confirmation.',
       dict(parent=PAR,arms=ARMS,rho=RHO),['p4489_rank.py','p4489_effect.py','p4489_upstream.py'],True)
def branch(t,old,layer,l,states,meta,labels,inc,shadows,store,mat,devpos,positions,devcnt):
    active=next((i for i,(a,b) in enumerate(WINDOWS) if a<=l<b),None)
    mids=[];scales=[]
    def grab(_,args,out):
        if active is not None:mids.append(out)
    def before(_,args):
        if active is not None and len(mids)>=devcnt:
            r,c,_=positions[len(mids)-devcnt]
            scales.append(args[0][r,c].float().norm(dim=1,keepdim=True))
    with layer.mlp.register_forward_hook(grab),layer.post_attention_layernorm.register_forward_pre_hook(before):
        for j,(mask,rot) in enumerate(meta):states[j]=old.apply(layer,states[j],mask,rot)
    cache=[]
    if active is not None:
        mu=mat@t.cat(mids[:devcnt])[devpos].float()
        for j,(r,c,b) in enumerate(positions):
            take=(r//4==active);a=r[take];h0=c[take];slots=b[take]
            raw=mids[j+devcnt][a,h0].float()-mu[slots]
            size=scales[j][take]
            scale=RHO*size
            d=raw*(scale/raw.norm(dim=1,keepdim=True).clamp_min(1e-12))
            inc[j][take]+=d;cache.append((a,h0,d,scale))
        mids.clear();dose=[]
    for k,arr in enumerate(shadows):
        for j,(mask,rot) in enumerate(meta[devcnt:]):
            if active is None:
                arr[j]=old.apply(layer,arr[j],mask,rot)
                continue
            a,h0,d,scale=cache[j]
            if k>=2:d=d.roll(1,-1)
            if k%2:d=-d
            def alter(_,args,out):
                ori=out[a,h0].float()
                out[a,h0]=(ori-d).to(out.dtype)
                actual=ori-out[a,h0].float()
                dose.append(t.stack([actual.square().sum(),scale.square().sum(),
                            ((actual.norm(dim=1,keepdim=True)/scale)**2).sum(),scale.new_tensor(float(len(a)))]))
            with layer.mlp.register_forward_hook(alter):arr[j]=old.apply(layer,arr[j],mask,rot)
    if active is not None:store('dose',t.stack(dose).reshape(4,-1,4).transpose(0,1))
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
    resp.extend([base-val((x.float()-dx).to(x.dtype)),base-val((x.float()+dx).to(x.dtype))])
    rows=t.arange(2*HOLD,device='cuda');outgoing={}
    for j,(left,_) in enumerate(WINDOWS):
        src=(rows//8)*8+rows%4+4*j
        for h0,key in enumerate(['live','wrong','direct']):
            for b0,sign in enumerate(['-','+']):
                y=resp[2*h0+b0]
                temp=t.zeros_like(natural);temp[r,pos]=y
                out=(scale[:,:,None]*temp[src]).sum(1)
                outgoing[key+str(left)+sign]=out
                if key=='live':
                    for pos0 in HEAD:outgoing['only'+str(pos0)+str(left)+sign]=out if pos0==l else out*0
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
                    if l==5:shadows=[[x.clone() for x in states[devcnt:]] for _ in range(4)]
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
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    raw=np.load(D/'scores.npy');orig=np.load(fact.D/'scores.npy')
    for k in ['base','self','v']:need(np.array_equal(raw[:,idx(k),:15],orig[:,fact.idx(k),:15]),'replay')
    y=center(raw);f=fam(q);votes=b.color(raw.reshape(-1,16),q).reshape(-1,L)
    answer={};tab=[];summary=[]
    for i,name in enumerate(['card','profile']):
        ix=slice(i*HOLD,(i+1)*HOLD)
        ref=y[ix,0]-y[ix,idx('v')]
        r={};answer[name]=r;vectors=[]
        for l,end in WINDOWS:
            suff=str(l)
            di={k:.5*(y[ix,idx(k+suff+'+')]-y[ix,idx(k+suff+'-')]) for k in KINDS}
            doses=sum(np.load(D/f'dose{a}.npy').astype(float) for a in range(l,end))[i*85:(i+1)*85].sum(0)
            ds=np.sqrt(doses[:,0::2]/doses[:,1::2])
            need(np.isfinite(ds).all() and ds.min()>=.95 and ds.max()<=1.05,'dose')
            b=di['live']-di['wrong'];vectors.append(b)
            r[suff]=dict(dose=ds.tolist(),net=projection(ref,b,f),
                live=projection(ref,di['live'],f),wrong=projection(ref,di['wrong'],f),
                direct=stats(di['live'],di['direct'],di['wrong'],f))
            for k in KINDS:
                score0=projection(ref,di[k],f)
                summary.append(dict(frame=name,window=l,arm=k,record=score0['record'][0],interaction=score0['interaction'][0],
                    minus=int((votes[ix,idx(k+suff+'-')]!=votes[ix,0]).sum()),plus=int((votes[ix,idx(k+suff+'+')]!=votes[ix,0]).sum())))
        r['diff']=projection(ref,vectors[0]-vectors[1],f)
        r['passed']=all(z[0]>=.02 and z[1]>0 for u in [r['diff'],r['5']['net']] for z in u.values())
    for i,row in enumerate(q['cases'][DEV:]):
        tab.append(dict(case=row['case_id'],noun=row['noun'],part=row['field'],**{k:int(votes[i,j]) for j,k in enumerate(ARMS)}))
    return answer,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
