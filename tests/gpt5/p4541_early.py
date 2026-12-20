"""Name-terminal causal mediation. Only an equal-ID state is exchanged. Read only its subsequent V at two edges."""
from p4541_route import *
from p4541_bridge import terminal,read8
ARMS42=['clean','hs0','hs12','hs16','hs20','hs24','wrong24','pin']
PROTOCOL=dict(arms=ARMS42,scope='Post-hoc test of route suggested by trace_fixed. Same P4541 paired cohort with exact name-end token match. Primary alternate name, 382 different plus 276 same-color pairs. Secondary scientific 56 and 35. Both orders and directions. No tuning. No weight change. 3 GiB stage budget and 2400s timeout.',
 treatment='Only replace residual at last token of plant name after k blocks. Causal earlier prefix remains recipient. From there recompute this single position through B30; only its V values in B28/H6 and B30/H5 can affect the final prompt position (recipient Q,K and other context paths). Final token replays downstream freely. No adapter fit, no use of answer or future states as estimator. Compare to direct donor pinning of both V values already measured in source.tailV.',
 controls='Clean and embedding swap must be bitwise unchanged, direct V pin must exactly reproduce source.tailV; causal replay name V at both heads must match native. Rotate donor-receiver delta at hs24 by 1; realized post-BF16 norm ratio within 5%. Split native scores and only readout FP32. Report R=1-error-energy over actual V pair or original tailV score effect, family bootstrap 4000, genus balanced. Require R>.5 with lower>.5 for both query orders on different pairs in both scores vs desired donor and superior to wrong24 to claim numerical recovery. No identity or edit conclusion from target imitation. Fixed checkpoint sequence from prior read-only trace (hs0,12,16,20,24), not an independent search for first layer.',
 sensitivity='Binary illustrative at 5pp under .1 discordance, counts unique species and nominal only; no power claim on sparse true binding. Unadjusted intervals exploratory, no additional family opened.')
def roster(X):
    idx,u,j,tags,st,en,ids=layout(X)
    sel=np.arange(5808).reshape(726,2,2,2)
    item=idx[sel];end=ids[item,en[item]]
    keep=(end[:,:,:,0]==end[:,:,:,1]).all(2)
    require(keep.sum(0).tolist()==[91,658],'strata')
    a=sel[keep].reshape(-1);raw=np.r_[a,a[:4]];ix=idx[raw]
    unique,inverse=np.unique(ix,return_inverse=True)
    require(np.array_equal(ids[ix,en[ix]],ids[ix[np.arange(len(ix))^1],en[ix]])and len(raw)==3000,'size')
    return raw,ix,unique,inverse,en[ix]
def edge(t,net,layer,E,x,mask,rot,last,end,ii,vname,l):
    angles=tuple(a[ii,last][:,None].expand(-1,64,-1)for a in rot)
    Q,K,V=net.qkv(layer,pad(t,E),angles)
    _,k0,v0=net.qkv(layer,x,rot)
    def full(v,w):
        r=v[None].expand(8,-1,-1,-1,-1).clone()
        r[:,ii,:,last,:]=w[:,:,:8].permute(0,2,1,3)
        return r.flatten(0,1)
    k,v=full(k0,K),full(v0,V)
    require(t.equal(vname[:,0],v0[ii,HEAD[l],end]),'native V')
    v[t.arange(64,device='cuda'),HEAD[l],end.repeat(8)]=vname.transpose(0,1).reshape(64,128)
    q=Q[:,:,:8].permute(2,0,1,3).flatten(0,1)[:,:,None,:].expand(-1,-1,64,-1).contiguous()
    out=t.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask.repeat(8,1,1,1),scale=layer.self_attn.scaling)
    h=out.view(8,8,40,64,128)[:,ii,:,last,:].reshape(8,8,5120)
    v=E+layer.self_attn.o_proj(pad(t,h))[:,:8]
    return v+layer.mlp(layer.post_attention_layernorm(pad(t,v)))[:,:8]
def run(p,d,X):
    raw,ix,u,j,end=roster(X);src=DIR/'source/local'
    t,old,log=engine.gpu_entry(d,seconds=2400);u0=np.r_[u,u[:(-len(u))%8]]
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        sub=dict(meta=dict(qid=X['meta']['qid'][u0]))
        hs,pos,mask,rot=prepare(t,net,sub);ii=t.arange(8,device='cuda');peer=ii^1
        jobs=t.tensor(j,device='cuda');ends=t.tensor(end,device='cuda');fin=t.cat(pos)[jobs];values={};doses=[]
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
                        if l in [0,12,16,20,24,28,30]:
                            clean=x[ii,k];other=clean[peer]
                            require(t.equal(name[:,0],clean)and t.equal(name[:,1],clean),'name end native '+str(l))
                        if l in [0,12,16,20,24]:
                            name[:,ARMS42.index('hs'+str(l))]=other
                        if l==24:
                            diff=other.float()-clean.float()
                            name[:,6]=clean.float()+diff.roll(1,1)
                            doses.append(t.stack([diff.norm(dim=1),(name[:,6].float()-clean.float()).norm(dim=1)],1))
                        if l in HEAD:
                            a=layer.self_attn
                            val=a.v_proj(layer.input_layernorm(pad(t,name)))[:,:8,128:256].contiguous()
                            val[:,7]=val[peer,0]
                            values.setdefault(l,[]).append(val)
                        if l<30:names[at]=terminal(t,net,layer,name,x,mask,rot,k,ii,True,-1)[0]
                    if l>=28:
                        if l in HEAD:y=edge(t,net,layer,final[at],x,mask,rot,last,k,ii,val,l)
                        else:y=terminal(t,net,layer,final[at],x,mask,rot,last,ii,True,-1)[0]
                        final[at]=y
                del table
                for i,x in enumerate(hs):hs[i]=old.apply(layer,x,mask,rot)
                if l%3==0 or l>=27:log('B'+str(l),l+1,41)
        del hs
        y=t.cat(final)
        ref=np.load(src/'h40.npy',mmap_mode='r')
        out=old.bits(y)
        require(np.array_equal(out[:,0],ref[raw,0])and np.array_equal(out[:,0],out[:,1])and np.array_equal(out[:,7],ref[raw,7]),'endpoint reproduction')
        np.save(d/'h40.npy',out)
        np.savez(d/'partial.npz',V28=old.bits(t.cat(values[28])),V30=old.bits(t.cat(values[30])),dose=t.cat(doses).cpu().numpy(),
                 read=read8(t,net,y).cpu().numpy(),native=native_scores(t,net,y,log),raw=raw,ix=ix)
        log('done',41,41)
if __name__=='__main__':
    X=fields('eval');raw,ix,u,j,end=roster(X)
    p=plan(PROTOCOL,['bridge','source','route','early'],['source','paired','trace_fixed','calibration'])
    p.update(rows=raw.tolist(),nominal=check_phase(.05,len(set(X['meta']['subject'][ix])),.10))
    require(p['nominal']['pass'],'size')
    execute(sys.argv[1],p,run,X)
