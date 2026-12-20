"""P4503 two independent context switches, and conjunction of candidate V groups and cue."""
from p4503_base import *
import p4503_engine as en,p4503_groups as gr,p4503_split as sp
ROOT=BASE/'partners';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='1063d8139e971c270c6414d5af16527aad385b7d8eea215f40fcbec14abe56bb'
SUB='f5119cfc0c78af8e7226d0507f08118ba4c6ca03a27314f6e00878f584b67ae0'
SPEC=[[i,'none',k] for i in range(4) for k in ['none','all','cue','none']]
NAMES=[b+'_'+k for b in ['alone','before','after','both'] for k in ['base','V','cue','cuePair']]
def prior():prior03();checkmod(gr,PAR);checkmod(sp,SUB)
def design():
    return plan03(__file__,'partners','部位词与 G3、G6 是否必须联合，B25 的条件性来自哪侧',
      'B25 同时限定到部位词和两个值组仍能恢复条件响应。B23–24 与 B26–27 提供的背景可能相互替代，也可能由一侧承担。',
      '两个独立开关对应较早和较晚的其余层。每格保持 B25 原状、换前文 V、只换部位词 V 或再限制到指定两组。直接检验结合，避免串乘两次恢复分。',
      'Exposed after split/groups. Test conjunction for F contrast change at V given both neighbors switched. '
      'Require R>.5, signed lower>.5 for cuePair vs full V, noninferior within .10 to cue and group pair '
      '(lower gain >-.10). Separate context target I=D11-D00 where D is switch effect. Before and after '
      'contributions are both-order average marginals, require R>.5 signed lower>.5 gain .10 lower>0 versus '
      'other side on V and cuePair. Report interaction. Both frames, precisions, 10/11 and part/double. '
      'Anchor natural and previous stages first15 exact and tail max <1e-4. 4000 family draws seed4475, CUDA2700s 72MiB.',
      dict(parent=PAR,positions=SUB,groups=[3,6],arms=NAMES),
      ['p4503_engine.py','p4503_groups.py','p4503_interaction.py','p4503_split.py','p4503_select.py'],True)
@threadpool_limits.wrap(limits=3)
def trace(D,q,spec):
    # First field is a bit mask: 1 exchanges B23/24, 2 exchanges B26/27.
    n=len(spec);anchors=[(0,'base'),(n,'truePart')]
    arms=[(k,) for _,k in anchors for _ in spec]
    pos=strata(q)[DEV:]
    need(tuple(spec[0])==(0,'none','none') and n<=16,'baseline')
    need(set(pos)=={58,45},'position')
    rows=testrows(q);L=n
    need(len(arms)==2*n and origins(q)==dict(samePosition=N,sameLast=N),'grid')
    t,old,log=live.runner(D)
    def vector(xs):return t.tensor(xs,device='cuda',dtype=t.long)
    def donor(idx):return t.arange(8,device='cuda')[None,:]^(idx[:,None]*4)
    A=vector([mix.idx(a[0]) for a in arms])
    idP=donor(vector([0]*(2*n)))
    def positions(p):
        i=t.arange(64,device='cuda')
        masks=dict(none=i<0,all=i<63,cue=i==p,after=(i>p)&(i<63))
        return [t.stack([masks[s[k]] for s in spec]).view(n,1,1,64,1) for k in [1,2]]
    pick={p:positions(p) for p in [45,58]}
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[]

        for i in range(0,len(rows),8):
            x,mask,rot,_=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
            need(all(t.equal(v[:4],v[4:]) for v in (mask,*rot)),'position or mask')

        for l in range(40):
            if l==28:
                L=2*n
                ends=[x.repeat(2,1,1) for x in ends]
                X=t.cat(ends,1).transpose(0,1).float().contiguous()
            live.disk(D);cache=[];unit=[];C=vector([((s[0]>>int(l>25))&1) for s in spec] if 23<=l<28 and l!=25 else [0]*L)
            idC=donor(C)
            with net.block(l) as layer:
                att=layer.self_attn;ml=layer.mlp
                if l<23:
                    for j,(mask,rot) in enumerate(meta):
                        states[j]=old.apply(layer,states[j],mask,rot)
                        if l==22:ends.append(states[j][:,-1].unsqueeze(0).expand(L,-1,-1).contiguous())
                    if l%4==3 or l==22:log('B'+str(l),l+1,41)
                    continue
                if l in HEAD:
                    saved=t.tensor(np.load(mix.D/f'pin{l}.npy'),device='cuda').view(t.bfloat16)
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    Y=ends[j]
                    Q,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    if l==25:
                        need(len(set(pos[ix]))==1,'batch cue');p=int(pos[j*8]);k2=K.roll(4,0);v2=V.roll(4,0)
                        need(t.equal(K[:,:,:p],k2[:,:,:p]) and t.equal(V[:,:,:p],v2[:,:,:p]),'identical prior')
                    pieces=[]
                    for beg in range(0,L,6):
                        end=min(L,beg+6);size=end-beg;cut=slice(beg,end)
                        def kv(z,y,side):
                            if l==25:
                                buf=t.where(pick[p][side][cut],(v2 if side else k2)[None],z[None])
                            else:buf=z[idC[cut]].contiguous()
                            buf[:,:,:,-1]=y[cut];return buf
                        a=kv(K,k1,0);v=kv(V,v1,1)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l==25:
                        # For each background, change only V at the part token, G3 and G6.
                        g=t.arange(5120,device='cuda')//640
                        heads[3::4]=t.where(((g==3)|(g==6))[None,None,:],heads[2::4],heads[0::4])
                        del k2,v2
                    if l in HEAD:
                        h=HEAD[l]*128
                        pair=heads[0,:,h:h+256].clone()
                        need(t.equal(pair[:,:128],saved[ix,0]),'same head')
                        pin=pair[idP]
                        pin[:,:,:128]=saved[ix][idP,A[:,None]]
                        heads[:,:,h:h+256]=pin
                        pin=pin.transpose(0,1).contiguous()
                    else:pin=None
                    if l>=28:cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),pin))
                    pre0=pack(Y)+att.o_proj(pack(heads));mid=layer.post_attention_layernorm(pre0)
                    if l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        unit.append(z[:,:L,9998].contiguous());M=ml.down_proj(z)
                        del z
                    else:M=ml(mid)
                    ends[j]=unpack(pre0+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'natural replay')

                if l<28:
                    log('B'+str(l),l+1,41)
                    continue
                if l==34:
                    unit0=old.bits(t.cat(unit));np.save(D/'unit.npy',unit0)
                    for a,b in anchors:
                        need(np.array_equal(unit0[:,a],np.load(mix.D/'unit.npy')[:,mix.idx(b)]),'unit')
                native=t.cat(ends,1).transpose(0,1)
                # net.block discards each layer after this iteration. No disk weight change.
                X=nw.extend(t,net,layer.float(),X,meta,cache,l,L,C,None)
                need(t.isfinite(X).all(),'finite')
                cache.clear();log('B'+str(l),l+1,41)
        raw=live.base.util.logits(t,net,native.contiguous())
        ids=sum(net.hues,[]);sizes=list(map(len,net.hues))
        weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
        def readout(v):
            z=norm(v.float())@weights.T
            return t.stack([r.logsumexp(-1) for r in z.split(sizes,-1)],-1).cpu().numpy()
        np.savez(D/'scores.npz',native=raw,tail32=readout(X))
        log('done',41,41)



def run(q,s):save99(D,q,PAR);trace(D,q,SPEC)
def verify():
    raw,err=en.reference(D,16,[(0,0),(12,9)])
    for mode in ['native','tail32']:
        x=raw[mode];a=np.load(sp.D/'scores.npz')[mode]
        for j in [0,16]:
            b=x[:,j+np.array([0,1,2,12,13,14]),:15]
            c=a[:,j+np.array([0,2,4,8,10,12]),:15]
            need(np.array_equal(b,c) if mode=='native' else np.max(abs(b-c))<1.e-4,'same grid')
    return raw,err
def components(y,i):
    d=y[:,::4]-y[:,i::4]
    a,b,c,z=np.moveaxis(d,1,0)
    return z-a,(b-a+z-c)/2,(c-a+z-b)/2,z-b-c+a
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw,err=verify();rep=dict(anchor=err);out=[]
    g=np.load(gr.D/'scores.npz')
    log=cpu_log(D) if first else lambda *a:None
    for i,((mode,label,v),(_,_,w)) in enumerate(zip(views03(raw),views03(g))):
        for (fr,y),(_,p) in zip(panels03(v),panels03(w)):
            block='_'.join([mode,label,fr]);r=rep[block]={}
            t=y[:,12]-y[:,13];u=y[:,12]-y[:,15]
            z=r['both']=fit01(q,t,u,y[:,12]-y[:,14])
            z['vsPair']=stats99(q,t,u,p[:,1]-p[:,11])['gain']
            z['qualified']=bool(z['R'][0]>.5 and z['signed'][1]>.5 and min(z['gain'][1],z['vsPair'][1])>-.1)
            out.append(dict(target=block,arm='both',R=z['R'][0],signed=z['signed'][0],passed=z['qualified']))
            for j,k in enumerate(['V','cue','cuePair'],1):
                target,a,b,joint=components(y,j)
                for l,p0,c in [('early',a,b),('late',b,a)]:
                    name=k+'_'+l;z=r[name]=fit01(q,target,p0,c)
                    z['qualified']=passed03(z)
                    out.append(dict(target=block,arm=name,R=z['R'][0],signed=z['signed'][0],passed=z['qualified']))
                r[k+'_joint']=ratio(dot00(joint,joint),dot00(target,target),fam(q))
        log(mode+label,i+1,4)
    return rep,en.records(q,raw,NAMES),out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
