"""Counterfactual split: receiver context vs noun mass and within-name allocation."""
from p4491_base import *
import p4491_joint as joint
from itertools import permutations
ROOT=BASE/'factor';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='7cdb4b7ae05268dc935f3fadf1d07ba8df764ba7f333c98794b94920c7944caf'
ARMS=['base','self','v','byW','byM','opposite','mean','devBoth','devNoPart','devW','devM',
      'qDev','qOpp','roll','oppositeN','alias','neighbor','other','aliasN','neighborN','otherN','one28','one30']
L=len(ARMS);idx=ARMS.index
need(L==prec.L,'precision layout')
def prior():prior91();checkmod(joint,PAR)
def design():
    return plan91(__file__,'factor','同一物名下分离花果读取和接收语境对干预的作用',
       '对物名 V 的真实干预，物种与部位交互主要由接收语境决定，换用另一部位读入仍能重现。',
       '同名花果两题交叉物名总质量和内部选择。把同一物名内容差按这些权重写入自然末位双头。控制直接项、等幅另一部位、邻居异名、错位，并用相同高精度路径复核。',
       'Conditional on P4491 joint, new activation assay. Clean head minus D=m sum(w*(V-Vdev)). '
       'Use all eight corners of receiver plant part, mass m and within probabilities w from same '
       'name before the two prompts diverge. Effect is pinned self minus resulting y. Optional arms '
       'inject signed offsets from other prompts, not addressing algorithms. Base/self/v score first 15 '
       'exact P4489 and original FP32 tail max error <1e-4. Shapley split of flower minus fruit causal '
       'response with signed projections, for single species contrast and within-genus difference. '
       'Receiver dominates if projection >.50 lower>.50 and swap both masses and probabilities across parts '
       'R>.50 lower>.40 for raw per-case effect and its interaction, both frames and native and tail32. '
       'Alternative readout dominance if W+M >.50 lower>.50. Repeat with equal head norm swap. '
       'Secondary: norm matched correct alias predicts same-query response R>.1 and >=.05 gain lower>0 '
       'over matched wrong sibling alias and rotation for per-case and interaction both frames, both precisions. '
       'BF16 effective RMS ratio [.95,1.05] for matched arms. Name contrast transfer vs spelling not '
       'persistent editing. 4000 family resamples seed4475, no blind test, CUDA 2700 s 72 MiB.',
       dict(labels=ARMS,joint=PAR),['p4491_joint.py'],True)
def changes(q,l):
    p,n=al.parts(q);a=packet(l,q)
    w,pi,V,v0,m,m0,Q=a
    m=m[:,:1];m0=m0[:,:1];w=w[:,0];pi=pi[:,0];Q=Q[:,0]
    d=V-v0;sw=np.arange(TOTAL)^4
    need(np.array_equal(d,d[sw]) and np.array_equal(p,1-p[sw]),'same name different part')
    def term(mass,p0):return np.einsum('ij,ijk->ik',mass*p0,d)
    core=term(m,w);other=term(m[sw],w[sw])
    ref=term(m0,pi)
    need(np.allclose(core,actual(l,q),atol=1e-8),'actual')
    def norm(z):
        amp=np.linalg.norm(z,axis=1,keepdims=True)
        need(amp.min()>1e-12,'normalization')
        return z*np.linalg.norm(core,axis=1,keepdims=True)/amp
    keys=f64(np.load(rec.D/f'head{l}.npz')['k'])
    mean=np.stack([Q[:DEV][p[:DEV]==k].mean(0) for k in range(2)])
    def attention(q0):
        x=np.einsum('ij,ikj->ik',q0,keys)/128**.5
        x=np.where(np.arange(10)<n[:,None],x,-np.inf);x=np.exp(x-x.max(1,keepdims=True))
        return x/x.sum(1,keepdims=True)
    need(np.allclose(attention(Q),w,atol=1e-8),'QK')
    vals=dict(byW=term(m,w[sw]),byM=term(m[sw],w),opposite=other,mean=(core+other)*.5,
          devBoth=ref,devNoPart=.5*(ref+ref[sw]),devW=term(m,pi),devM=term(m0,w),
          qDev=term(m,attention(mean[p])),qOpp=term(m,attention(mean[1-p])),
          roll=np.roll(core,1,axis=1),oppositeN=norm(other))
    for j,key in enumerate(['alias','neighbor','other'],1):
        temp=core[np.arange(TOTAL)^j]
        vals[key]=temp;vals[key+'N']=norm(temp)
    for h0 in HEAD:vals['one'+str(h0)]=core if h0==l else core*0
    return np.stack([vals[key][DEV:] for key in ARMS[3:]]).astype(np.float32)
@threadpool_limits.wrap(limits=3)
def run(q,s):
    contract(q);save(D/'source.json',dict(joint=PAR,capture=balanced.PAR,grid=digest(q)))
    t,old,log=runner(D)
    rows=q['cases'][DEV:]
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[];trace={}
        reg=t.tensor(paths.role(rows),device='cuda')
        for i in range(0,len(rows),8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
        for l in range(40):
            disk(D);cache=[];att_dose=[];unit=[]
            with net.block(l) as layer:
                att=layer.self_attn;ml=layer.mlp
                if l<28:
                    for j,(mask,rot) in enumerate(meta):
                        states[j]=old.apply(layer,states[j],mask,rot)
                        if l==27:ends.append(states[j][:,-1][None].expand(L,-1,-1).contiguous())
                    if l==27:X=t.cat(ends,1).transpose(0,1).float().contiguous()
                    if l%4==3:log('B'+str(l),l+1,41)
                    continue
                if l in HEAD:
                    factors=fact.prepared(q,l,t)
                    vec=changes(q,l);np.save(D/f'd{l}.npy',vec)
                    d=t.tensor(vec,device='cuda')
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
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
                        att_dose.append((heads[:,:,sl].float()-H).square().sum(2).T)
                        pin=heads[:,:,sl.start:adj.stop].transpose(0,1).contiguous()
                    else:pin=None
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),pin))
                    pre0=pack(Y)+att.o_proj(pack(heads));mid=layer.post_attention_layernorm(pre0)
                    if l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        unit.append(z[:,:L,9998]);M=ml.down_proj(z)
                    else:M=ml(mid)
                    ends[j]=unpack(pre0+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'natural replay')
                if l in HEAD:
                    actual0=t.cat(att_dose).cpu().numpy()
                    need(np.array_equal(actual0[:,:3],np.load(sym.D/f'b{l}.npz')['dose'][:,:3]),'actual dose')
                    np.save(D/f'dose{l}.npy',actual0)
                if l==34:
                    unit0=old.bits(t.cat(unit));np.save(D/'unit.npy',unit0)
                    need(np.array_equal(unit0[:,:3],np.load(sym.D/'b34.npz')['z'][:,:3]),'unit')
                native=t.cat(ends,1).transpose(0,1)
                # net.block discards each layer after this iteration. No disk weight change.
                X=prec.extend(t,net,layer.float(),X,meta,cache,l)
                need(t.isfinite(X).all() and t.equal(X[:,0],X[:,1]),'self32')
                cache.clear();log('B'+str(l),l+1,41)
        raw=base.util.logits(t,net,native.contiguous())
        old0=np.load(sym.D/'scores.npy')
        need(np.array_equal(raw[:,:3,:15],old0[:,:3,:15]),'native scores')
        ids=sum(net.hues,[]);sizes=list(map(len,net.hues))
        weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
        def readout(v):
            z=norm(v.float())@weights.T
            return t.stack([r.logsumexp(-1) for r in z.split(sizes,-1)],-1).cpu().numpy()
        np.savez(D/'scores.npz',native=raw,tail32=readout(X))
        log('done',41,41)

def split(d,f):
    # 0 means fruit, 1 flower. Marginal contribution averaged over all six orders.
    points={}
    for r in [0,1]:
        for m in [0,1]:
            for w in [0,1]:
                name=['v','byW','byM','opposite'][(r!=m)*2+(r!=w)]
                points[r,m,w]=d[name].reshape(85,2,2,2,11)[:,1-r]
    z=points[1,1,1]-points[0,0,0]
    vals=[np.zeros_like(z) for _ in range(3)]
    for perm in permutations(range(3)):
        x=[0,0,0]
        for j in perm:
            prev=points[tuple(x)]
            x[j]=1
            vals[j]+=(points[tuple(x)]-prev)/6
    need(np.allclose(z,sum(vals),atol=1e-10),'split')
    need(np.allclose(z[:,0]-z[:,1],cross(d['v'])),'contrast')
    report={}
    for tag,fn in [('species',lambda x:x),('interaction',lambda x:x[:,0]-x[:,1])]:
        v=fn(z)
        out=report[tag]={}
        for k,p0 in zip(['receiver','mass','within','selection'],vals+[vals[1]+vals[2]]):
            out[k]=dict(projection=align(fn(p0),v,f),R=fitstat(v,fn(p0),v*0,f)['R'])
    return report
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    a=np.load(D/'scores.npz');f=fam(q);old=np.load(prec.D/'precision.npz')
    need(np.array_equal(a['native'][:,:3,:15],old['native'][:,:3,:15]),'bf16 replay')
    replay=float(np.max(abs(a['tail32'][:,:3]-old['tail32'][:,:3])))
    need(replay<1e-4,'fp32 replay')
    for l in HEAD:need(np.array_equal(np.load(D/f'd{l}.npy'),changes(q,l)),'D')
    dose=sum(np.load(D/f'dose{l}.npy').astype(float) for l in HEAD)
    yy={k:center(v) for k,v in a.items()};out={'replay':replay};summary=[];table=[]
    votes=b.color(a['native'].reshape(-1,16),q).reshape(-1,L)
    for i,name in enumerate(FRAMES):
        sl=slice(i*HOLD,(i+1)*HOLD);r=out[name]={}
        amp=dose[sl].sum(0);r['rms']={k:float(np.sqrt(amp[j]/amp[2])) for j,k in enumerate(ARMS)}
        need(all(.95<=r['rms'][k]<=1.05 for k in ('roll','oppositeN','aliasN','neighborN','otherN')),'RMS')
        for mode,y in yy.items():
            v=y[sl]
            d={k:v[:,1]-v[:,j] for j,k in enumerate(ARMS)}
            parts=split(d,f);ref=d['v'];z=r[mode]=dict(parts=parts)
            for j,k in enumerate(ARMS):
                fit0=stats(ref,d[k],ref*0,f)
                z[k]=dict(record=fit0['record']['R'],interaction=fit0['interaction']['R'])
                summary.append(dict(frame=name,mode=mode,arm=k,record=z[k]['record'][0],
                        interaction=z[k]['interaction'][0],rms=r['rms'][k],changes=int((votes[sl,1]!=votes[sl,j]).sum()) if mode=='native' else None))
            for k in ['receiver','selection']:
                z[k+'_dominant']=all(parts[m][k]['projection'][1]>.50 for m in parts)
            z['receiver_pass']=bool(z['receiver_dominant'] and all(v0[0]>.50 and v0[1]>.40 for v0 in z['opposite'].values()))
            z['alias_tests']={k:stats(ref,d['aliasN'],d[k],f) for k in ['neighborN','roll']}
            z['alias_pass']=all(t0['passed'] for item in z['alias_tests'].values() for t0 in item.values())
    for j,row in enumerate(q['cases'][DEV:]):
        table.append(dict(case=row['case_id'],noun=row['noun'],part=row['field'],taxon=row['taxon'],
                          **{k:int(votes[j,t0]) for t0,k in enumerate(ARMS)}))
    return out,table,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
