"""Original Qwen3 color task. Paired, query-head-local content and selection interventions."""
from p4541_bridge import prepare,execute,engine,pad,native_scores
from p4541_base import *
ARMS41=['F','heads','K','V','KV','Q','QKV','tailV','restV','afterV','allV','adjV','wrongV','V28','V30','head28','head30','K28','K30','ownName','changedV','sameTokenV','nextV','afterKV','allKV','allQKV','otherName','otherOrder','wrongHead','ownOrder','selfV','selfHead']
DESIGN=dict(scope='New interventions on exposed names only. All fixed congeneric pairs in P4534 primary/same with same token counts within each register, both orders and both recipients, no response filtering. Append two jasmine scientific examples as sentinels only, common names not equal length. No changes to weights, instructions, prefix, self attention siblings or colors supplied. All directions measured under identical operations.',
 heads='Final query B28/H6 and B30/H5. At one selected query-head per block replace only name positions in K (selection), V (content), both, last name or earlier values, Q, modes crossing Q and KV. Replace donor original vectors in a single expanded head AFTER GQA expansion at aligned positions, no changing shared GQA siblings. A second block sees actual downstream recipient Q,K,V unless replaced. heads=both clean whole head outputs. Neighbor heads +1 with shared KV projection, head-space rolled updates, real after-O amplitude and direct pin of other name/order as diagnostic controls. F, selfV, selfHead and allQKV endpoints must reproduce original or donor-head arrays exactly, even after the first replacement. Exclude any ties from positive success.',
 targets='Primary: 11 centered score displacement V or K vs measured swap of both whole heads, assess 1-SSE/sum(target^2) including both recipients grouped per genus then bootstrap families. V-route requires R>.5 with lower>.5, superior to K, adjacent and wrong, both registers/orders. Does not establish necessity or location of parameter memories. Report dose, without calling a small intervention selective. Match pre-O size in wrong-direction control within 5% two layers. Technical replays before promotion.',
 behavior='Separate reference axis from effect imitation. For different colors measure joint gain towards donor and both donor hits/recipient loss, reverse directions; same-color BOTH original successes subsequently lost. Additional descriptive reference: whole-head swap vs true different species scores, stability across names vs across orders; cross-name transfer uses same other-register donor on both heads for both recipients, pair difference cancels common effects. Controls with no outcome selection. No blind claims, no other attributes.',
 validation='Sensitivity intervals use whole-family resampling; no power claim for single case or weak side effects. Current subset is a diagnostic, not an independent panel. No sweep or tuning.')
def layout(X):
    r=X['meta'];p,q,m=meta()
    starts=np.array([q[j]['start']for j in r['qid']]);ends=np.array([q[j]['pos'][0]for j in r['qid']])
    lengths=ends-starts+1;grid,pairs=grids(X);indices=[];tag=[]
    for k,n in [('primary',413),('same',313)]:
        tr=pairs[k];v=tr[(lengths[tr[:,0]]==lengths[tr[:,1]]).all((1,2))]
        require(len(v)==n,'cohort');indices.extend(v.transpose(0,2,3,1).reshape(-1).tolist());tag+=[k]*n
    # Only matched scientific jasmine rows plus padding; additional controls unavailable are placeholders.
    indices=np.array(indices+[0,1,2,3]*2)
    require(len(indices)==5816 and len(tag)==726,'layout')
    u,j=np.unique(indices,return_inverse=True);a,b=indices[::2],indices[1::2]
    require(np.array_equal(starts[a],starts[b])and np.array_equal(ends[a],ends[b]),'alignment')
    ids=np.array([q[k]['ids']+[0]*(64-len(q[k]['ids']))for k in r['qid']])
    name=(np.arange(64)>=starts[:,None])&(np.arange(64)<=ends[:,None])
    require(np.array_equal(np.where(name[a],0,ids[a]),np.where(name[b],0,ids[b])),'identical outside')
    require((r['subject'][a]!=r['subject'][b]).all()and (r['genus'][a]==r['genus'][b]).all(),'pair')
    return indices,u,j,tag,starts,ends,ids
def masks(t,idx,st,en,ids):
    pos=np.arange(64);start=st[idx,None];end=en[idx,None];flip=np.arange(len(idx))^1
    a=(pos>=start)&(pos<=end);tail=pos==end
    altered=ids[idx]!=ids[idx[flip]]
    return t.tensor(np.stack([a,tail,a&~tail,pos>end,np.ones_like(a),pos==start,a&altered,a&~altered,pos==end+1,~a],1),device='cuda')
def replace(t,net,layer,E,x,mask,rot,last,ii,l,m):
    angles=tuple(a[ii,last][:,None].expand(-1,64,-1)for a in rot)
    Q,K,V=net.qkv(layer,pad(t,E),angles)
    _,K0,V0=net.qkv(layer,x,rot)
    A=layer.self_attn;pieces=[];pair=ii^1
    z=l in HEAD
    if z:
        h=HEAD[l]
        # Build only a single head's K,V packet with replacements by name/position.
        ik=t.full((32,),-1,dtype=t.long,device='cuda');iv=ik.clone()
        ik[[2,4,6,17 if l==28 else 18]]=0
        iv[[3,4,6,13 if l==28 else 14]]=0
        for j,w in [(7,1),(8,2),(9,3),(10,4),(20,6),(21,7),(22,8)]:iv[j]=w
        ik[23]=iv[23]=3;ik[[24,25]]=4;iv[[24,25]]=4
        kd=m[:,ik,:]&(ik>=0)[None,:,None];vd=m[:,iv,:]&(iv>=0)[None,:,None]
        Q[:,h,[5,6,25]]=Q[pair,h,0][:,None]
    for s in range(0,32,8):
        def expand(base,term):
            b=base[None].expand(8,-1,-1,-1,-1).clone()
            b[:,ii,:,last,:]=term[:,:,s:s+8].permute(0,2,1,3)
            return b
        k=expand(K0,K);v=expand(V0,V)
        if z:
            for block,raw,predicate in [(k,K0,kd),(v,V0,vd)]:
                block[:,:,h]=t.where(predicate[:,s:s+8].transpose(0,1)[...,None],raw[pair,h][None],block[:,:,h])
            if s==8:
                v[3,:,h+1]=t.where(m[:,0,:,None],V0[pair,h+1],v[3,:,h+1])
            if s==24:
                v[6,:,h]=t.where(m[:,0,:,None],V0[:,h],v[6,:,h])
        q=Q[:,:,s:s+8].permute(2,0,1,3).flatten(0,1)[:,:,None,:].expand(-1,-1,64,-1).contiguous()
        out=t.nn.functional.scaled_dot_product_attention(q,k.flatten(0,1),v.flatten(0,1),attn_mask=mask.repeat(8,1,1,1),scale=A.scaling)
        pieces.append(out.view(8,8,40,64,128)[:,ii,:,last,:])
        del k,v,q,out
    return t.cat(pieces,1), (Q,K0,V0)if z else None
def local(t,l,layer,h,base,natural,E,ii):
    H=HEAD[l];A=layer.self_attn;pair=ii^1;w=h[:,:,H]
    require(t.equal(w[:,0],natural)and t.equal(w[:,25],natural[pair]),'head identity '+str(l))
    # Realized update against the unmodified head on the intervened recipient trajectory.
    before=base[:,:,H];donor=natural[pair]
    w[:,1]=donor
    w[:,15 if l==28 else 16]=donor
    w[:,26]=natural[ii^5];w[:,27]=natural[ii^3]
    w[:,19]=natural[ii^4];w[:,29]=natural[ii^2]
    w[:,31]=natural
    for j,k in [(12,3),(28,1)]:
        diff=w[:,k].float()-before[:,k].float()
        w[:,j]=before[:,j].float()+diff.roll(1,1)
    send=A.o_proj(pad(t,h.flatten(2)))[:,:32]
    raw=A.o_proj(pad(t,base.flatten(2)))[:,:32]
    delta=send.float()-raw.float()
    dose=t.stack([(w.float()-before.float()).norm(dim=2),delta.norm(dim=2)],-1)
    out=E+send
    return out+layer.mlp(layer.post_attention_layernorm(pad(t,out)))[:,:32],dose,w.contiguous(),before.contiguous()
def compute(p,d,X):
    import p4540_cuda as fast
    t,old,log=engine.gpu_entry(d,seconds=2400)
    indices,unique,jobs,tags,start,end,ids=layout(X)
    n=len(indices);u=np.r_[unique,unique[:(-len(unique))%8]]
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        sub=dict(meta=dict(qid=X['meta']['qid'][u]))
        hs,pos,mask,rot=prepare(t,net,sub)
        ii=t.arange(8,device='cuda');look=t.tensor(jobs,device='cuda')
        region=masks(t,indices,start,end,ids)
        traces={};log('inputs',1,41)
        for l in range(40):
            check_write(d,3*2**30)
            with net.block(l)as layer:
                if l>=28:
                    table=t.cat(hs);where=t.cat(pos)
                    if l==28:
                        E=table[look,where[look]]
                        ends=[x[:,None,:].repeat(1,32,1)for x in E.split(8)]
                    if l in HEAD:
                        native=t.from_numpy(X['detail']['clean'+str(l)][indices]).view(t.bfloat16).cuda()
                        heads=[];dose=[];reference=[];qkv=[]
                    for j,e in enumerate(ends):
                        block=slice(j*8,j*8+8);row=look[block]
                        x=table[row];last=where[row]
                        base=fast.terminal(t,net,layer,e,x,mask,rot,last).view(8,32,40,128)
                        if l in HEAD:
                            h,src=replace(t,net,layer,e,x,mask,rot,last,ii,l,region[block])
                            y,mag,w,before=local(t,l,layer,h,base,native[block],e,ii)
                            heads.append(w);reference.append(before);dose.append(mag)
                            q,k,v=src;target=HEAD[l]
                            qkv.append(t.cat([q[:,target,:1],k[:,target],v[:,target]],1).contiguous())
                        else:
                            val=e+layer.self_attn.o_proj(pad(t,base.flatten(2)))[:,:32]
                            y=val+layer.mlp(layer.post_attention_layernorm(pad(t,val)))[:,:32]
                        require(t.equal(y[:,0],y[:,30])and t.equal(y[:,0],y[:,31])and t.equal(y[:,25],y[:,1]),'sham and all swap')
                        ends[j]=y
                        if j%400==0 and l in HEAD:log('edge'+str(l),j+1,len(ends))
                    del table
                    if l in HEAD:
                        for key,val in [('pre',reference),('post',heads),('qkv',qkv)]:traces[key+str(l)]=old.bits(t.cat(val))
                        traces['dose'+str(l)]=t.cat(dose).cpu().numpy()
                        del heads,reference,qkv,dose,val
                for j,x in enumerate(hs):hs[j]=old.apply(layer,x,mask,rot)
                if l%4==0 or l>=27:log('B'+str(l),l+1,41)
        del hs
        H=t.cat(ends);ref=np.load(X['d']/'h40.npy',mmap_mode='r')
        require(np.array_equal(old.bits(H[:,0]),ref[indices,0]),'endpoint F')
        scores=native_scores(t,net,H,log)
        require(np.allclose(scores[:,0,:11],X['L'][indices,0],rtol=0,atol=1e-5),'F score')
        np.savez(d/'patch.npz',scores=scores,idx=indices,**traces)
        np.save(d/'h40.npy',old.bits(H))
        log('done',41,41)
if __name__=='__main__':
    X=fields('eval');indices,u,j,tags,start,end,ids=layout(X)
    p=plan(DESIGN,['bridge','source'],['law'])
    p.update(arms=ARMS41,rows=indices.tolist(),tags=tags,inputs=sha(R/'eval/offline_plan.json'),
             nominal=check_phase(.05,len(np.unique(X['meta']['subject'][indices[:-8]])),.1))
    require(p['nominal']['pass'],'size')
    execute(sys.argv[1],p,compute,X)
