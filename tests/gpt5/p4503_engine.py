"""Common B25 prefix and head interventions with independent frozen anchors."""
from p4503_base import *
@threadpool_limits.wrap(limits=3)
def trace(D,q,spec,hook=None,keep=()):
    # Entries are (other four blocks exchanged, key positions at B25, value positions at B25).
    n=len(spec);anchors=[(0,'base'),(n,'truePart')]
    arms=[(k,) for _,k in anchors for _ in spec]
    pos=strata(q)[DEV:];retain=[]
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
            live.disk(D);cache=[];unit=[];C=vector([s[0] for s in spec] if 23<=l<28 and l!=25 else [0]*L)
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
                        if hook:hook(t,heads,ix,att)
                        if keep:retain.append(old.bits(heads[list(keep)].transpose(0,1)))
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
        if keep:np.save(D/'h25.npy',np.concatenate(retain,axis=0))
        log('done',41,41)


def reference(D,n,checks):
    raw,err=nw.compare(D,[(0,'base'),(n,'truePart')])
    for mode in ['native','tail32','unit']:
        def get(d):return f64(np.load(d/'unit.npy'))[:,:,None] if mode=='unit' else np.load(d/'scores.npz')[mode]
        x=get(D);old=get(keys.D)
        for i,j in checks:
            for k in [0,1]:
                y=x[:,i+k*n,:15];z=old[:,j+k*14,:15]
                diff=float(np.max(abs(y-z)))
                need(diff<1.e-4 if mode=='tail32' else np.array_equal(y,z),'keys '+mode+' '+str((i,j,diff)))
                err[mode]=max(err.get(mode,0),diff)
    return raw,err
def records(q,x,names):
    tops=x['native'][:,:,:11].argmax(-1);colors=q['design']['colors']
    return [dict(case=r['case_id'],noun=r['noun'],**{k+a:colors[tops[i,j+b]] for j,k in [(0,'natural_'),(len(names),'pooled_')]
             for b,a in enumerate(names)}) for i,r in enumerate(testrows(q))]
