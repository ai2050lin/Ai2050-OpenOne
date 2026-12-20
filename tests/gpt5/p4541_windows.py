"""Factorial test of earlier contextual reads that produced the observed name-end signal."""
from p4541_early import roster,edge,read8,terminal
from p4541_route import *
WINDOWS=dict(scope='Post-hoc mechanism isolation for hs12 (impact_fixed). Same matched end-token pairs, keep query and own current K,V live. No changes to actual prompt prefix. During a marked layer, present the donor prefix K,V before the final name token to that single receiver position (all heads). Other locations stay clean. Only name-position prefix differs causally. Subsequent terminal score path only sees the resulting two isolated V edges. No full-field overwrite.',
 design='8 subsets = all combinations of B0..3 bit1, B4..7 bit2, B8..11 bit4, equal-width chronological split, no layer search. All on must reconstruct the other natural final name state at hs12 exactly and the previous hs12-only score experiment. All off natural. Retain negative estimates, nonadditivity, and necessity vs sufficiency. Compare all masks with all-on via genus equal SSE and family bootstrap. Secondary only; no dominance unless same single window lower R>.5 on both orders native/read AND complement upper R<.5. Not a general memory claim.',
 example='1010 and 4458. 2400s maximum. Input identity, clusters, membership, token equality, same receipt and power scope as early.')
def history(t,net,layer,E,x,mask,rot,last,ii,bit):
    # Arm index is first in packed attention; at current position every arm uses its own evolving state.
    angles=tuple(a[ii,last][:,None].expand(-1,64,-1) for a in rot)
    Q,K,V=net.qkv(layer,pad(t,E),angles)
    _,K0,V0=net.qkv(layer,x,rot)
    sources=ii[None,:]^((ii[:,None]&bit)!=0).long()
    def pack(base,current):
        v=base[sources]
        v[:,ii,:,last,:]=current[:,:,:8].permute(0,2,1,3)
        return v.flatten(0,1)
    q=Q[:,:,:8].permute(2,0,1,3).flatten(0,1)[:,:,None,:].expand(-1,-1,64,-1).contiguous()
    att=layer.self_attn
    out=t.nn.functional.scaled_dot_product_attention(q,pack(K0,K),pack(V0,V),attn_mask=mask.repeat(8,1,1,1),scale=att.scaling)
    h=out.view(8,8,40,64,128)[:,ii,:,last,:].reshape(8,8,5120)
    v=E+att.o_proj(pad(t,h))[:,:8]
    return v+layer.mlp(layer.post_attention_layernorm(pad(t,v)))[:,:8]
def run(p,d,X):
    raw,ix,u,j,end=roster(X);src=DIR/'early/local'
    t,old,log=engine.gpu_entry(d,seconds=2400);u0=np.r_[u,u[:(-len(u))%8]]
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        sub=dict(meta=dict(qid=X['meta']['qid'][u0]))
        hs,pos,mask,rot=prepare(t,net,sub);ii=t.arange(8,device='cuda');peer=ii^1
        jobs=t.tensor(j,device='cuda');ends=t.tensor(end,device='cuda');fin=t.cat(pos)[jobs];values={}
        for l in range(40):
            check_write(d,2*2**30)
            with net.block(l)as layer:
                table=t.cat(hs)
                if l==0:
                    v=table[jobs,ends]
                    require(t.equal(v[::2],v[1::2]),'embedding equal')
                    names=[x[:,None].repeat(1,8,1)for x in v.split(8)]
                if l==28:
                    final=[x[:,None].repeat(1,8,1)for x in table[jobs,fin].split(8)]
                for at in range(len(names)):
                    sl=slice(at*8,at*8+8);x=table[jobs[sl]];last=fin[sl];k=ends[sl]
                    if l<=30:
                        name=names[at]
                        require(t.equal(name[:,0],x[ii,k]),'native name-end')
                        if l in (4,8,12):
                            require(t.equal(name[:,7],x[peer,k]),'continued donor')
                            require(t.equal(name[:,0],name[:,7^((1<<(l//4))-1)]),'untouched')
                        if l in HEAD:
                            a=layer.self_attn
                            val=a.v_proj(layer.input_layernorm(pad(t,name)))[:,:8,128:256].contiguous()
                            values.setdefault(l,[]).append(val)
                        if l<12:names[at]=history(t,net,layer,name,x,mask,rot,k,ii,1<<(l//4))
                        elif l<30:names[at]=terminal(t,net,layer,name,x,mask,rot,k,ii,True,-1)[0]
                    if l>=28:
                        if l in HEAD:y=edge(t,net,layer,final[at],x,mask,rot,last,k,ii,val,l)
                        else:y=terminal(t,net,layer,final[at],x,mask,rot,last,ii,True,-1)[0]
                        final[at]=y
                del table
                for i,x in enumerate(hs):hs[i]=old.apply(layer,x,mask,rot)
                if l%3==0 or l>=27:log('B'+str(l),l+1,41)
        del hs
        y=t.cat(final)
        ref=np.load(src/'h40.npy',mmap_mode='r');out=old.bits(y)
        require(np.array_equal(out[:,0],ref[:,0])and np.array_equal(out[:,7],ref[:,2]),'full reproduction')
        np.save(d/'h40.npy',out)
        np.savez(d/'window.npz',V28=old.bits(t.cat(values[28])),V30=old.bits(t.cat(values[30])),
                 read=read8(t,net,y).cpu().numpy(),native=native_scores(t,net,y,log),raw=raw,ix=ix)
        log('done',41,41)
if __name__=='__main__':
    X=fields('eval');raw,ix,u,j,end=roster(X)
    p=plan(WINDOWS,['bridge','source','route','early','windows'],['early','impact_fixed'])
    p.update(rows=raw.tolist(),nominal=check_phase(.05,len(set(X['meta']['subject'][ix])),.10))
    require(p['nominal']['pass'],'size')
    execute(sys.argv[1],p,run,X)
