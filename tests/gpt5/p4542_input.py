"""Intervene upstream at the actual embedding and inhibit the change of a source sublayer's write, keeping its baseline contribution."""
from p4542_causal import *
from p4541_early import edge as edge8
MODES='F W liveMLP liveAttn skip frozenMLP03 frozenMLP4plus frozenAttn03'.split()
SOURCE=dict(arms=MODES,scope='Follow-up on the same exposed pairs. No identity generalization claim. Actual aligned embedding row swap before the last name token; both endpoints equal original at onset. No mask or suffix change. Divergence can travel from these positions to the last name token only in B4..11 and from there to final only by two specified V edges. Reference W and F checked vs 24-arm runs. Native checkpoint equivalence required, no fitted quantities.',
 treatment='Recipient natural stream preserved. At source positions only, pins use recipient clean sublayer OUTPUT (before add). Live MLP means pin attention B0..10. Live Attn means pin MLP B0..10. Skip means pin both, retain residual adds with BF16 rounding. Other three pin only named module in indicated period. Block 11 source writes cannot reach name end by B11. Unlike re-summing increments, unclamped sublayers run on the actual modified input each step. Evaluate full path target, not the direct skip identity.',
 diagnostic='Report squared recovery of donor prefix by layer plus hs12, V and final R. Energy and directional projection plus same-color errors, both orders and actual labels. Distinguish direct word difference and positions with same token after a difference. To prefer specific live MLP or attention route require above .5 family lower and other upper below .5 at both orders native/read for alias diff and gain vs skip >0 lower. Treat period dependence as exploratory, no absolute localization. 2400 s.')
def update(t,net,layer,l,x,h,kk,mask,rot,k,ii):
    # h indexed batch, arm, position, hidden. Causal attention keeps later positions invisible.
    nexts=[];loc=ii[:,None];peer=ii^1
    for arm in range(8):
        v=x.clone()
        v[loc,kk]=h[:,arm]
        q,ks,vs=net.qkv(layer,v,rot)
        att=layer.self_attn
        out=t.nn.functional.scaled_dot_product_attention(q,ks,vs,attn_mask=mask,scale=att.scaling)
        o=att.o_proj(out.transpose(1,2).contiguous().view(8,64,5120))
        if arm==0:clean_o=o
        if arm in (2,4) or (arm==7 and l<4):
            o[loc,kk[:,:-1]]=clean_o[loc,kk[:,:-1]]
        y=v+o;z=layer.mlp(layer.post_attention_layernorm(y))
        if arm==0:clean_m=z
        if arm in (3,4) or (arm==5 and l<4) or (arm==6 and l>=4):
            z[loc,kk[:,:-1]]=clean_m[loc,kk[:,:-1]]
        nexts.append((y+z)[loc,kk])
    nxt=t.stack(nexts,1)
    if l<4:nxt[:,1:,-1]=nxt[:,:1,-1].clone()
    require(t.equal(nxt[:,1,:-1],nxt[peer,0,:-1]),'live donor')
    return nxt
def energy(t,x,changed,shared):
    delta=x.float()-x[:,:1].float()
    target=delta[:,1:2]
    measures=t.stack([sq(target-delta),sq(delta),dot(delta,target)],-1)
    return t.stack([(measures*f[:,None,:,None]).sum(2) for f in (changed,shared)],1)
def run(p,d,layout):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout
    t,old,log=engine.gpu_entry(d,seconds=2400);u0=np.r_[u,u[:(-len(u))%8]]
    width=int((diff|same).sum(1).max());require(end.min()>=width,'source span')
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        sub=dict(meta=dict(qid=X['meta']['qid'][u0]))
        hs,pos,mask,rot=prepare(t,net,sub);ii=t.arange(8,device='cuda')
        jobs=t.tensor(j,device='cuda');ends=t.tensor(end,device='cuda');fin=t.cat(pos)[jobs];values={}
        kk=ends[:,None]-t.arange(width,-1,-1,device='cuda')
        dmask,smask=[t.tensor(y,device='cuda').gather(1,kk[:,:-1]) for y in (diff,same)]
        traces=[];src=D/'causal/local';ref=np.load(src/'causal.npz')
        for l in range(40):
            check_write(d,2*2**30)
            with net.block(l)as layer:
                table=t.cat(hs)
                if l==0:
                    clean=table[jobs[:,None],kk]
                    packed=clean[t.arange(len(jobs),device='cuda')^1,None].repeat(1,8,1,1)
                    packed[:,0]=clean
                    require(t.equal(packed[:,0,-1],packed[:,1,-1]),'same end')
                    names=[v.clone()for v in packed.split(8)]
                    del clean,packed
                if l==12:
                    names=[v[:,:,-1].contiguous() for v in names]
                    z=old.bits(t.cat(names))
                    require(np.array_equal(z[:,:2],np.load(src/'hs12.npy',mmap_mode='r')[:,:2]),'F W hs12')
                    np.save(d/'hs12.npy',z)
                if l==28:final=[x[:,None].repeat(1,8,1)for x in table[jobs,fin].split(8)]
                tr=[]
                for at in range(len(names)):
                    sl=slice(at*8,at*8+8);x=table[jobs[sl]];last=fin[sl];k=ends[sl]
                    if l<12:
                        a=names[at];require(t.equal(a[:,0],x[ii[:,None],kk[sl]]),'native source')
                        tr.append(energy(t,a[:,:,:-1],dmask[sl],smask[sl]))
                        names[at]=update(t,net,layer,l,x,a,kk[sl],mask,rot,k,ii)
                    elif l<=30:
                        name=names[at]
                        require(t.equal(name[:,0],x[ii,k]),'native name-end')
                        if l in HEAD:
                            val=layer.self_attn.v_proj(layer.input_layernorm(pad(t,name)))[:,:8,128:256].contiguous()
                            values.setdefault(l,[]).append(val)
                        if l<30:names[at]=terminal(t,net,layer,name,x,mask,rot,k,ii,True,-1)[0]
                    if l>=28:
                        if l in HEAD:y=edge8(t,net,layer,final[at],x,mask,rot,last,k,ii,val,l)
                        else:y=terminal(t,net,layer,final[at],x,mask,rot,last,ii,True,-1)[0]
                        final[at]=y
                if l<12:traces.append(t.cat(tr).cpu().numpy())
                del table
                for i,x in enumerate(hs):hs[i]=old.apply(layer,x,mask,rot)
                log('B'+str(l),l+1,41)
        y=t.cat(final);out=old.bits(y)
        require(np.array_equal(out[:,:2],np.load(src/'h40.npy',mmap_mode='r')[:,:2]),'F,W h40')
        np.save(d/'h40.npy',out)
        data=dict(V28=old.bits(t.cat(values[28])),V30=old.bits(t.cat(values[30])),
                 read=read8(t,net,y).cpu().numpy(),native=native_scores(t,net,y,log),
                 raw=raw,ix=ix,traces=np.stack(traces))
        np.savez(d/'input.npz',**data)
        for k in ['V28','V30','native']:require(np.array_equal(data[k][:,:2],ref[k][:,:2]),k)
        log('done',41,41)
if __name__=='__main__':
    layout=layout42();p=protocol(sys.argv[1],SOURCE,['input','causal'],['causal'])
    p.update(rows=layout[1].tolist(),nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[2]])),.10))
    require(p['nominal']['pass'],'eligibility')
    gpu(p,run,layout)
