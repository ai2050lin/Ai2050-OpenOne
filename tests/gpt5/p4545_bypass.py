"""Bypass the two late V edges with the same hs12 source, then expand to natural donor cues. No weight changes."""
from p4545_base import *
from p4545_baseline import protocol45
from p4541_bridge import terminal as propagate
ARMS2='F W restV V K KV restKV early middle late nearKV topKV donor12 naturalEnd naturalName naturalPrefix'.split()
PLAN=dict(SCOPE45,arms=ARMS2,cuda=True,seconds=3600,
 purpose='After observing weak transfer through only two V edges: is the bottleneck at B28/6 & B30/5? Reuse exact hs12 from route. No new unit selection. All 726 pairs. No comparison uses a color label as an intervention.',
 method='Final position unmodified through B11. From B12..39 evolve actual query and self KV; other positions held natural except selected incoming final-query edges. Carry W name-terminal state starting hs12 through B38 using own earlier prefix. W = original selected V only, restV complement across layers/heads, V all, K all, KV both, restKV both except the two V edges. early/middle/late only B12..19,20..27,28..39 KV by same W. nearKV and topKV use hs12 of preceding-only or 32-head route. donor12 starts from other natural terminal hs12 and continues with recipient prefix. naturalEnd uses true donor name-terminal KV each layer. naturalName uses donor name span and naturalPrefix uses all strictly earlier donor positions. All latter diagnostic only: prefix includes possible post-name copies. No changing final hs12 or prompt, no new claims on earlier post-name tokens.',
 test='Require F,W native and final states exact on all 5808 with old route. Compare cross-name prediction of antisymmetric swap differences via family-held-out scalar and natural species contrast vs same-order other name. Require positive family lower for both names/orders and both scoring precisions to support transfer. Compare projection toward reference and same-color damage separately. Compare W,restV,V,K,restKV to KV intervention. Marginal effects conditional, no path uniqueness. Only F,W,KV,naturalPrefix h40 plus 16 native and read score columns saved. Budget <350 MiB, logger floor 1096 MiB plus reserve.')
def final_update(t,net,layer,Y,x,mask,rot,fin,end,start,ii,states,l,choice):
    # 8 terminal states, 16 final states per input. Always compute native-shape projections.
    angle=lambda pos:tuple(a[ii,pos][:,None].expand(-1,64,-1)for a in rot)
    Q,K,V=net.qkv(layer,pad(t,Y),angle(fin))
    _,kk,vv=net.qkv(layer,pad(t,states),angle(end))
    _,k,v=net.qkv(layer,x,rot)
    require(t.equal(kk[:,:,0],k[ii,:,end]) and t.equal(vv[:,:,0],v[ii,:,end]),'terminal kv')
    other=ii^1;loc=t.arange(64,device='cuda')
    heads=HEAD.get(l,-1)
    out=[]
    for s in [0,8]:
        def replace(base,cur,tail,key):
            r=base.repeat(8,1,1,1).view(8,8,40,64,128)
            r[:,ii,:,fin,:]=cur[:,:,s:s+8].permute(0,2,1,3)
            # Advanced indices ii and end give [batch,arm,head,d].
            y=tail[:,:,choice[s:s+8]].transpose(1,2).contiguous()
            if s==0:
                orig=base[ii,:,end]
                if key:
                    y[:,1:4]=orig[:,None]
                else:
                    y[:,1]=orig
                    y[:,4]=orig
                    if heads>=0:
                        y[:,1,heads]=tail[:,heads,1]
                        y[:,2,heads]=orig[:,heads];y[:,6,heads]=orig[:,heads]
                if l>=20:y[:,7]=orig
            else:
                if not 20<=l<28:y[:,0]=base[ii,:,end]
                if l<28:y[:,1]=base[ii,:,end]
                y[:,5]=base[other,:,end]
            r[:,ii,:,end,:]=y
            if s==8:
                sel=((loc>=start[:,None])&(loc<=end[:,None]))[:,None,:,None]
                r[6]=t.where(sel,base[other],r[6])
                r[7]=t.where((loc<fin[:,None])[:,None,:,None],base[other],r[7])
            return r.flatten(0,1)
        q=Q[:,:,s:s+8].permute(2,0,1,3).flatten(0,1)[:,:,None,:].expand(-1,-1,64,-1).contiguous()
        a=t.nn.functional.scaled_dot_product_attention(q,replace(k,K,kk,True),replace(v,V,vv,False),attn_mask=mask.repeat(8,1,1,1),scale=layer.self_attn.scaling)
        out.append(a.view(8,8,40,64,128)[:,ii,:,fin,:].reshape(8,8,5120))
    z=Y+layer.self_attn.o_proj(pad(t,t.cat(out,1)))[:,:16]
    return z+layer.mlp(layer.post_attention_layernorm(pad(t,z)))[:,:16]
def run(p,d,layout):
    X,ix,u,j,ids,start,end,tok,before,same=layout
    src=D/'route/local';h=np.load(src/'hs12.npy',mmap_mode='r')
    t,old,log=engine.gpu_entry(d,seconds=3600);u0=np.r_[u,u[:(-len(u))%8]]
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        hs,pos,mask,rot=prepare(t,net,dict(meta=dict(qid=X['meta']['qid'][u0])))
        ii=t.arange(8,device='cuda');idx=t.tensor(j,device='cuda')
        st=t.tensor(start,device='cuda');ends=t.tensor(end,device='cuda');last=t.cat(pos)[idx]
        require(t.equal(last[::2],last[1::2]) and (ends<last).all().item(),'visibility')
        choice=t.tensor([0,1,1,1,1,1,1,1,1,1,3,2,4,0,0,0],device='cuda')
        for l in range(40):
            with net.block(l)as layer:
                if l>=12:
                    table=t.cat(hs)
                    if l==12:
                        initial=t.tensor(np.array(h),device='cuda').view(t.bfloat16)
                        require(t.equal(initial[:,0],table[idx,ends]),'raw hs12')
                        names=[t.cat([v,v[ii^1,:1],v[:,:3]],1)for v in initial.split(8)]
                        del initial
                        final=[v[:,None].repeat(1,16,1)for v in table[idx,last].split(8)]
                    for at,N in enumerate(names):
                        sl=slice(at*8,at*8+8);k=ends[sl];fin=last[sl];x=table[idx[sl]]
                        require(t.equal(N[:,0],x[ii,k]) and t.equal(final[at][:,0],x[ii,fin]),'natural B'+str(l))
                        final[at]=final_update(t,net,layer,final[at],x,mask,rot,fin,k,st[sl],ii,N,l,choice)
                        if l<39:names[at]=propagate(t,net,layer,N,x,mask,rot,k,ii,True,-1)[0]
                    del table
                if l<39:
                    for i,x in enumerate(hs):hs[i]=old.apply(layer,x,mask,rot)
                log('B'+str(l),l+1,41)
        del names,hs
        a=t.cat(final);del final
        state=old.bits(a[:,[0,1,5,15]].contiguous())
        require(np.array_equal(state[:,:2],np.load(src/'h40.npy',mmap_mode='r')),'F W states')
        np.save(d/'h40.npy',state)
        data=dict(ix=ix,ids=ids,native=native_scores(t,net,a,log),read=np.concatenate([read8(t,net,b).cpu().numpy() for b in a.split(64)]))
        prior=np.load(src/'path.npz')
        require(np.array_equal(data['native'][:,:2],prior['native'][:,:2]),'paired native')
        require(np.allclose(data['read'][:,:2],prior['read'][:,:2],rtol=0,atol=1.e-4),'read')
        np.savez(d/'final.npz',**data)
        log('done',41,41)
if __name__=='__main__':
    p=protocol45('bypass',PLAN,['baseline','bypass'],['baseline','effects','cross'])
    layout=roster45()
    p.update(rows=layout[1].tolist(),nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[1]])),.10))
    require(p['nominal']['pass'],'conditions')
    gpu(p,run,layout)
