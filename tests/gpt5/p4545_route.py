"""Real prefix-edge switches for the final name position. Single-source-position suffix with fixed CUDA kernel sizes."""
from p4545_base import *
import p4543_replay as runner
NAMES='F W near far top1 drop1 top8 drop8 top32 drop32 random active key32 value32 K V B4to10 wrongV pinMLP fixed256 rand256 amp256 drop256 oracle256'.split()
SPEC=dict(SCOPE45,cuda=True,arms=NAMES,seconds=4800,
 rules='All arms use recipient query and self K,V at name end. Each earlier token supplies recipient K,V except switched layer-head edges: near only preceding position (contextual state), far except preceding, top1/8/32 from dev direct O attribution and exact complements. Random 32 disjoint layer matched; active 32 from clean head amplitude, same layer counts. key32 or value32 switches just K or V on these heads. K/V unrestricted all heads. B4to10 excludes B11. wrongV keeps intended K and changes earlier V donor to a matched different species of same reference, see match; analyze only valid controls. B4..11 MLP arms have fully open earlier KV, keeping actual attention. Pin MLP output to F, or let 256 products per block use live values and others F. Use fixed dev list, random disjoint, amplitude, complement, or observed top abs(z-zF)*norm(down) oracle, before down. No other changes.',
 criteria='Primary old matched-end alias different references. Claim head concentration only if top32 R lower>.5 and drop32 upper<.5 at hs12, native, FP32, both orders, positive paired lower vs random and active. MLP rescue relative to W-pinMLP same thresholds for fixed vs drop, random, amplitude. Secondary individual, nearest, actual oracle, K/V. All F/W hs12,V,hs40,native exactly reproduce P4542 for 2996 existing rows. F native all rows reproduce natural P4540. Reference behavior separately, count baseline-correct losses. Evaluate directional transfer of centered changes across names, scaled by regression fitted outside target family, compare zero and mismatched donor. Require positive lower R both directions, orders, precision for cross-name claim. Reject strong interpretation if label margin lacks both-order gain, or controls not separated. No blind claim.',
 storage='Save native hs12 for F,W,top32,near; h40 F,W; all scores, V28/30, measures of attention updates, MLP and post-block residuals for all eight blocks. Development head/unit ranks separate. Results estimated under 650 MiB; 1152 MiB free beyond 20GiB required by logger throughout.')
def flags(t,h,l):
    z=t.zeros((2,24,40),dtype=t.bool,device='cuda')
    z[:,1:4]=True
    for j in range(3):
        z[:,4+2*j]=h[j];z[:,5+2*j]=~h[j]
    z[:,10]=h[3];z[:,11]=h[4]
    z[0,12]=h[2];z[1,13]=h[2];z[0,14]=True;z[1,15]=True
    z[:,16]=l<11;z[:,17:]=True
    return z
def metric(t,x):
    a=x.float()-x[:,:1].float();w=a[:,1:2]
    return t.stack([sq(a-w),sq(a),dot(a,w)],-1)
def prefix(t,net,layer,E,x,wrong,mask,rot,k,ii,flag,units,dn):
    angles=tuple(a[ii,k][:,None].expand(-1,64,-1)for a in rot)
    Q,K,V=net.qkv(layer,pad(t,E),angles);att=layer.self_attn
    _,K0,V0=net.qkv(layer,x,rot)
    _,_,VW=net.qkv(layer,wrong,rot)
    pair=ii^1;pieces=[]
    r=t.arange(64,device='cuda')
    near=(r[None,:]==k[:,None]-1)[:,None,:,None]
    def pack(base,current,s,j):
        f=flag[j,s:s+8,None,:,None,None]
        d=base[pair]
        v=t.where(f,d[None],base[None])
        if s==0:
            v[2]=t.where(near,d,base)
            v[3]=t.where(near,base,d)
        if s==16 and j==1:v[1]=VW
        v[:,ii,:,k,:]=current[:,:,s:s+8].permute(0,2,1,3)
        return v.flatten(0,1)
    for s in range(0,24,8):
        q=Q[:,:,s:s+8].permute(2,0,1,3).flatten(0,1)[:,:,None,:].expand(-1,-1,64,-1).contiguous()
        out=t.nn.functional.scaled_dot_product_attention(q,pack(K0,K,s,0),pack(V0,V,s,1),attn_mask=mask.repeat(8,1,1,1),scale=att.scaling)
        pieces.append(out.view(8,8,40,64,128)[:,ii,:,k,:])
    h=t.cat(pieces,1).flatten(2)
    o=att.o_proj(pad(t,h))[:,:24]
    y=E+o
    mlp=layer.mlp
    v=layer.post_attention_layernorm(pad(t,y))
    z=mlp.act_fn(mlp.gate_proj(v))*mlp.up_proj(v)
    for i in range(18,24):
        src=z[:,i].clone();dst=z[:,0].clone()
        if i==18:z[:,i]=dst;continue
        if i==23:
            sel=((src.float()-dst.float()).abs()*dn).topk(256,-1).indices
        else:
            sel=units[(i-19)%3][None].expand(8,-1)
        if i==22:src,dst=dst,src
        z[:,i]=dst.scatter(1,sel,src.gather(1,sel))
    m=mlp.down_proj(z)[:,:24]
    nxt=y+m
    return nxt,t.stack([metric(t,x0)for x0 in [o,m,nxt]],1)
def run(p,d,layout):
    X,ix,u,j,ids,start,end,tok,before,same=layout
    t,old,log=engine.gpu_entry(d,seconds=4800)
    u0=np.r_[u,u[:(-len(u))%8]];A=len(NAMES)
    ref=SRC/'chain/local';chain=np.load(ref/'chain.npz')
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        hs,pos,mask,rot=prepare(t,net,dict(meta=dict(qid=X['meta']['qid'][u0])))
        ii=t.arange(8,device='cuda');idx=t.tensor(j,device='cuda')
        wrong=np.load(D/'match/local/match.npz')['wrong']
        alt=idx[t.tensor(wrong,device='cuda')]
        ends=t.tensor(end,device='cuda');last=t.cat(pos)[idx]
        data=np.load(D/'rank/local/fixed.npz')
        h=t.tensor(data['head'],device='cuda');units=t.tensor(data['units'],device='cuda')
        measures=[];values={}
        for l in range(40):
            check_write(d,1096*2**20)
            with net.block(l)as layer:
                table=t.cat(hs)
                if l==4:names=[v[:,None].repeat(1,A,1) for v in table[idx,ends].split(8)]
                if 4<=l<12:
                    flag=flags(t,h[:,l-4],l);dn=layer.mlp.down_proj.weight.float().norm(dim=0);trace=[]
                if l==12:
                    saved=old.bits(t.cat([v[:,[0,1,8,2]]for v in names]))
                    require(np.array_equal(saved[same,:2],np.load(ref/'hs12.npy',mmap_mode='r')[:-4,:2]),'hs12')
                    np.save(d/'hs12.npy',saved);del saved
                if l==28:final=[v[:,None].repeat(1,A,1)for v in table[idx,last].split(8)]
                if l>=4:
                    for at in range(len(names)):
                        sl=slice(at*8,at*8+8);k=ends[sl];fin=last[sl];x=table[idx[sl]]
                        if l<=30:
                            v=names[at]
                            require(t.equal(v[:,0],x[ii,k]),'natural name B'+str(l))
                            if l<12:
                                names[at],stats=prefix(t,net,layer,v,x,table[alt[sl]],mask,rot,k,ii,flag,units[l-4],dn)
                                trace.append(stats)
                            else:
                                if l in HEAD:
                                    val=layer.self_attn.v_proj(layer.input_layernorm(pad(t,v)))[:,:A,128:256].contiguous()
                                    values.setdefault(l,[]).append(val)
                                if l<30:
                                    names[at]=runner.step(t,net,layer,v[:,:,None],x,mask,rot,k[:,None],ii).squeeze(2)
                        if l>=28:
                            link=(val,k,HEAD[l])if l in HEAD else None
                            final[at]=runner.step(t,net,layer,final[at][:,:,None],x,mask,rot,fin[:,None],ii,link).squeeze(2)
                if 4<=l<12:measures.append(t.cat(trace).cpu().numpy())
                if l==30:names=[None]*len(names)
                del table
                if l<39:
                    for i,x in enumerate(hs):hs[i]=old.apply(layer,x,mask,rot)
                log('B'+str(l),l+1,41)
        del hs
        y=t.cat(final);del final
        out=old.bits(y[:,:2].contiguous())
        require(np.array_equal(out[same],np.load(ref/'h40.npy',mmap_mode='r')[:-4,:2]),'hs40')
        np.save(d/'h40.npy',out)
        record=dict(ix=ix,ids=ids,same=same,V28=old.bits(t.cat(values[28])),V30=old.bits(t.cat(values[30])),
            native=native_scores(t,net,y,log),read=np.concatenate([read8(t,net,v).cpu().numpy()for v in y.split(64)]),trace=np.stack(measures))
        np.savez(d/'path.npz',**record)
        for key in ['native','V28','V30']:require(np.array_equal(record[key][same,:2],chain[key][:-4,:2]),key)
        require(np.array_equal(record['native'][:,0],X['V'][ix,0]),'native F')
        log('done',41,41)
if __name__=='__main__':
    p=protocol('route',SPEC,['route'],['rank','panel','match'])
    layout=roster45()
    p.update(rows=layout[1].tolist(),nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[1]])),.10))
    require(p['nominal']['pass'],'cohort')
    original=runner.ARMS
    try:
        runner.ARMS=NAMES
        gpu(p,run,layout)
    finally:runner.ARMS=original
