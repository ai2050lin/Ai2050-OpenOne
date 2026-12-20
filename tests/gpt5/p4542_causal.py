"""P4542. Native BF16 causal tests of the pre-end reads at B4..11, routed downstream only via two V edges."""
from p4542_base import *
from p4541_early import terminal
ARMS='F W K V changed shared rawE contextual picked other random nonrandom large nonlarge single nonsingle Fzero Wzero Fnull Wnull rotate WfixMLP FaddMLP otherRescue'.split()
SPEC=dict(arms=ARMS,scope='Old matched 749 pairs both directions and orders. Primary alias 382 different, 276 same reference. Scientific secondary. Four padding rows excluded. 3000 seconds max. No classification of a native fact based on transfer. Identical P4541 windows execution except for these interventions.',
 treatment='F and W must reproduce P4541 windows [0,6] exactly. Only last name token reads earlier prefix in B4..11, its own query and self K,V remain live. W takes donor prefix across heads; K or V alone; only different or identical earlier name positions. rawE uses h_recipient + (embedding_donor - embedding_recipient) before each RMSNorm, contextual uses h_donor - embedding_delta. Both off-manifold. Neither equal to retraining. Prefix elsewhere identical. From B12 evolve name end normally. At final prompt only replace V from that name end for B28/H6 and B30/H5, recompute terminal position including downstream MLPs.',
 heads='Arms 8..15 restrict donor reads to selected heads or their complements after GQA expansion. Paired zeroing F,W at candidate and random pre-O. rotate uses F plus channel-rotated (picked-F) attention writes within each block, no accumulation of picked residual except this rotated difference. WfixMLP pins each end MLP write to F on W. FaddMLP pins F attention and W MLP writes. otherRescue routes complement reads and pins W MLP writes. Rescue is sufficiency conditional on external trajectory.',
 test='vs W-F, R in centered 11 scores; read precision and native; family bootstrap 4000 seed4540 equal genera. For both primary orders require candidate lower>.5, better than random and large, complement upper<.5. Apply same .5 sufficiency and complement rule to K/V, positions and skip splits. Same-color, natural damages, V28,V30 and hs12 separate. No validated scalar editing or full-answer accuracy.')
def prefix(t,net,layer,E,x,emb,mask,rot,k,ii,diff,same,take,c,r):
    peer=ii^1;angles=tuple(a[ii,k][:,None].expand(-1,64,-1) for a in rot)
    Q,K,V=net.qkv(layer,pad(t,E),angles)
    _,K0,V0=net.qkv(layer,x,rot)
    shift=emb[peer].float()-emb.float()
    _,Ke,Ve=net.qkv(layer,(x.float()+shift).to(x.dtype),rot)
    def pack(base,current,hyb,s,key):
        other=base[peer]
        if s==0:
            y=t.stack([base,other,other if key else base,base if key else other,
                       t.where(diff,other,base),t.where(same,other,base),hyb,hyb[peer]])
        else:
            y=t.where(take[s//8-1],other[None],base[None])
        y[:,ii,:,k,:]=current[:,:,s:s+8].permute(0,2,1,3)
        return y.flatten(0,1)
    heads=[]
    for s in (0,8,16):
        q=Q[:,:,s:s+8].permute(2,0,1,3).flatten(0,1)[:,:,None,:].expand(-1,-1,64,-1).contiguous()
        y=t.nn.functional.scaled_dot_product_attention(q,pack(K0,K,Ke,s,True),pack(V0,V,Ve,s,False),
            attn_mask=mask.repeat(8,1,1,1),scale=layer.self_attn.scaling)
        heads.append(y.view(8,8,40,64,128)[:,ii,:,k,:])
    h=t.cat(heads,1)
    h[:,16:18,c]=0;h[:,18:20,r]=0
    o=layer.self_attn.o_proj(pad(t,h.flatten(2)))[:,:24]
    delta=o[:,8].float()-o[:,0].float()
    o[:,20]=(o[:,0].float()+t.roll(delta,1,-1)).to(o.dtype)
    o[:,22]=o[:,0]
    norm=t.stack([sq(delta),sq(o[:,20].float()-o[:,0].float())],1)
    v=E+o
    m=layer.mlp(layer.post_attention_layernorm(pad(t,v)))[:,:24]
    m[:,21]=m[:,0];m[:,22]=m[:,1];m[:,23]=m[:,1]
    return v+m,norm
def choices(t,l,sel):
    heads=sel['selection'][str(l)]
    a=np.zeros((2,8,40),bool)
    for i,name in enumerate(['candidate','random','amplitude','best']):
        subset=heads[name]if i<3 else ([sel['best'][1]] if sel['best'][0]==l else [])
        a[0,i*2,subset]=True;a[0,i*2+1]=~a[0,i*2]
    a[1,[1,3,5]]=True;a[1,7]=a[0,1]
    return t.tensor(a,device='cuda')[:,:,None,:,None,None],heads['candidate'],heads['random']
def edge(t,net,layer,E,x,mask,rot,last,end,ii,vname,l,s):
    angles=tuple(a[ii,last][:,None].expand(-1,64,-1)for a in rot)
    Q,K,V=net.qkv(layer,pad(t,E),angles)
    _,k0,v0=net.qkv(layer,x,rot)
    def full(v,w):
        r=v[None].expand(8,-1,-1,-1,-1).clone()
        r[:,ii,:,last,:]=w[:,:,:8].permute(0,2,1,3)
        return r.flatten(0,1)
    k,v=full(k0,K),full(v0,V)
    if s==0:require(t.equal(vname[:,0],v0[ii,HEAD[l],end]),'native V')
    v[t.arange(64,device='cuda'),HEAD[l],end.repeat(8)]=vname.transpose(0,1).reshape(64,128)
    q=Q[:,:,:8].permute(2,0,1,3).flatten(0,1)[:,:,None,:].expand(-1,-1,64,-1).contiguous()
    out=t.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask.repeat(8,1,1,1),scale=layer.self_attn.scaling)
    h=out.view(8,8,40,64,128)[:,ii,:,last,:].reshape(8,8,5120)
    v=E+layer.self_attn.o_proj(pad(t,h))[:,:8]
    return v+layer.mlp(layer.post_attention_layernorm(pad(t,v)))[:,:8]
def run(p,d,layout):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout
    t,old,log=engine.gpu_entry(d,seconds=3000);u0=np.r_[u,u[:(-len(u))%8]]
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        sub=dict(meta=dict(qid=X['meta']['qid'][u0]))
        hs,pos,mask,rot=prepare(t,net,sub);ii=t.arange(8,device='cuda')
        jobs=t.tensor(j,device='cuda');ends=t.tensor(end,device='cuda');fin=t.cat(pos)[jobs];values={}
        dif,sh=[t.tensor(y,device='cuda')[:,None,:,None]for y in (diff,same)]
        norms=[];src=DIR/'windows/local';ref=np.load(src/'window.npz')
        for l in range(40):
            check_write(d,2*2**30)
            with net.block(l)as layer:
                table=t.cat(hs)
                if l==0:
                    emb=table;v=emb[jobs,ends]
                    require(t.equal(v[::2],v[1::2]),'embedding equal')
                if l==4:names=[x[:,None].repeat(1,24,1)for x in table[jobs,ends].split(8)]
                if 4<=l<12:opt=choices(t,l,p['selection']);n=[]
                if l==12:
                    del emb
                    np.save(d/'hs12.npy',old.bits(t.cat(names)))
                if l==28:final=[x[:,None].repeat(1,24,1)for x in table[jobs,fin].split(8)]
                if 4<=l:
                    for at in range(len(names)):
                        sl=slice(at*8,at*8+8);x=table[jobs[sl]];last=fin[sl];k=ends[sl]
                        if l<=30:
                            name=names[at]
                            require(t.equal(name[:,0],x[ii,k]),'native name-end')
                            if l in HEAD:
                                a=layer.self_attn
                                val=a.v_proj(layer.input_layernorm(pad(t,name)))[:,:24,128:256].contiguous()
                                values.setdefault(l,[]).append(val)
                            if l<12:
                                names[at],z=prefix(t,net,layer,name,x,emb[jobs[sl]],mask,rot,k,ii,dif[sl],sh[sl],*opt);n.append(z)
                            elif l<30:
                                names[at]=t.cat([terminal(t,net,layer,w,x,mask,rot,k,ii,True,-1)[0]for w in name.split(8,1)],1)
                        if l>=28:
                            out=[]
                            for s in (0,8,16):
                                w=final[at][:,s:s+8]
                                if l in HEAD:y=edge(t,net,layer,w,x,mask,rot,last,k,ii,val[:,s:s+8],l,s)
                                else:y=terminal(t,net,layer,w,x,mask,rot,last,ii,True,-1)[0]
                                out.append(y)
                            final[at]=t.cat(out,1)
                if 4<=l<12:norms.append(t.cat(n).cpu().numpy())
                del table
                for i,x in enumerate(hs):hs[i]=old.apply(layer,x,mask,rot)
                log('B'+str(l),l+1,41)
        del hs,names
        y=t.cat(final);del final
        out=old.bits(y);np.save(d/'h40.npy',out)
        require(np.array_equal(out[:,:2],np.load(src/'h40.npy',mmap_mode='r')[:,[0,6]]),'F,W h40')
        data=dict(V28=old.bits(t.cat(values[28])),V30=old.bits(t.cat(values[30])),
                 read=np.concatenate([read8(t,net,w).cpu().numpy()for w in y.split(128)]),
                 native=native_scores(t,net,y,log),raw=raw,ix=ix,norms=np.stack(norms))
        np.savez(d/'causal.npz',**data)
        for key in ['V28','V30','native']:require(np.array_equal(data[key][:,:2],ref[key][:,[0,6]]),key)
        log('done',41,41)
if __name__=='__main__':
    layout=layout42();p=protocol('causal',SPEC,['causal'],['rank'])
    p.update(rows=layout[1].tolist(),selection=read(D/'rank/local/fixed.json'),nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[2]])),.10))
    require(sys.argv[-1]=='local' and p['nominal']['pass'],'eligibility')
    gpu(p,run,layout)
