"""Cooperation experiment. Native tail and an independent higher-precision suffix on fixed prefix states."""
import p4524_base
import p4530_base as engine
from p4541_base import *
NAMES=['F','H','A','B','Afix','Aq','As','Fredirect']
SPEC=dict(names=NAMES,scope='Qwen3-14B offline. Original P4540 3776 items, no held data opened, no weight edit. Last visible prompt token only. Conditional causal diagnostics at F (clean) and A (remove B28/6); B removes B30/5, H both. No donor labels or new doses.',
 split='Afix=A with B30/5 natural head pinned; Aq=restore only final query on this head, As=restore only own-row K,V. Fredirect=F with A-induced B30/5. Prefix unchanged causally. I=(H-A-B+F), R=Afix-A, D=H-Afix-B+F. Query and self K,V split R by 2-order average. Test relative squared error, not causal percentages. Reverse transplant and clean self controls. If Afix-A alone reconstructs I with R2>.50 and family 95% lower>.50 in both precisions, retain as dominant; require same for within-genus differences in both orders. Negative, cancellation and low power reported.',
 fidelity='Native BF16 required to reproduce all 4 old h40 arms bitwise and both clean heads. 8 rows padded to 64. Sensitivity: BF16 prefix states frozen at each layer; all projections of those states, recipient terminal stream and readout recomputed float32 from B28 inclusive with original rotary angles. Not full FP32. Compare I in both precisions against ideal zero; require R2>.5 to call BF16 quantitatively robust. Do not attribute remaining discrepancy uniquely to quantization at any one layer.',
 use='Old material. One main observation/species, 33 clusters. Continuous diagnostics with 4000 whole-family bootstrap and directional agreement. Exposed, all secondary. Stream under 2400s with logs and resource gates.')
def pad(t,x):
    return t.nn.functional.pad(x.contiguous(),(0,0,0,64-x.shape[1]))
def prepare(t,net,X):
    q=read(source(4531,'material','questions.json'))
    hs=[];pos=[];rows=[q[v] for v in X['meta']['qid']]
    require(len(rows)%8==0,'padded input')
    for j in range(0,len(rows),8):
        batch=[dict(v,ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids'])))for v in rows[j:j+8]]
        x,mask,rot,k=inputs41(net,batch)
        hs.append(x);pos.append(k[:,-1])
    require(t.equal(mask,t.ones(64,64,dtype=t.bool,device='cuda').tril().expand_as(mask)),'causal')
    return hs,pos,mask,rot
def inputs41(net,batch):
    from p4440_order import inputs
    return inputs(net,batch)
def terminal(t,net,layer,E,x,mask,rot,last,ii,native,l):
    angles=tuple(a[ii,last][:,None].expand(-1,64,-1) for a in rot)
    Q,K,V=net.qkv(layer,pad(t,E),angles);Q=Q[:,:,:8];K=K[:,:,:8];V=V[:,:,:8]
    _,K0,V0=net.qkv(layer,x,rot)
    if l==30:
        Q[:,5,5]=Q[:,5,0]
        K[:,5,6]=K[:,5,0];V[:,5,6]=V[:,5,0]
    def pack(tensor,one):
        v=tensor[None].expand(8,-1,-1,-1,-1).clone()
        # Non-adjacent advanced indices put the recipient batch before the arm axis.
        v[:,ii,:,last,:]=one.permute(0,2,1,3)
        return v.flatten(0,1)
    k,v=pack(K0,K),pack(V0,V)
    q=Q.permute(2,0,1,3).flatten(0,1)[:,:,None,:]
    if native:
        q=q.expand(-1,-1,64,-1).contiguous();m=mask.repeat(8,1,1,1)
    else:m=mask[ii,:,last,:].unsqueeze(2).repeat(8,1,1,1)
    out=t.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=m,scale=layer.self_attn.scaling)
    h=out.view(8,8,40,-1,128)[:,ii,:,last if native else ii*0,:].contiguous()
    info=None
    if l in HEAD:
        j=HEAD[l];clean=h[:,0,j].clone()
        if l==28:
            h[:,[1,2,4,5,6],j]=0
            info=clean
        if l==30:
            a=h[:,2,j].clone()
            h[:,[1,3],j]=0;h[:,4,j]=clean;h[:,7,j]=a
            info=t.stack([clean,a,h[:,5,j],h[:,6,j],Q[:,j,0],Q[:,j,2],K[:,j,0],K[:,j,2],V[:,j,0],V[:,j,2]],1)
    val=E+layer.self_attn.o_proj(pad(t,h.flatten(2)))[:,:8]
    return val+layer.mlp(layer.post_attention_layernorm(pad(t,val)))[:,:8],info
def read8(t,net,E):
    # Groups in float using actual output normalization, only 11 groups needed in the FP32 control.
    idx=[v for group0 in net.hues for v in group0];w=net.net.lm_head.weight[idx].float()
    norm=net.net.model.norm
    xx=E.float();xx=xx*t.rsqrt(xx.square().mean(-1,keepdim=True)+norm.variance_epsilon)*norm.weight.float()
    small=xx@w.T
    return t.stack([t.logsumexp(g,-1)for g in small.split([len(x)for x in net.hues],-1)],-1)
def native_scores(t,net,E,log):
    rows=[]
    for j in range(0,len(E),8):
        L=net.logits(E[j:j+8].reshape(-1,5120)).float()
        scores=t.stack([t.logsumexp(L[:,g],1) for g in net.hues],1)
        vals,toks=L.topk(2,1);rows.append(t.cat([scores,toks.float(),vals],1).view(8,-1,15).cpu().numpy())
        if j%1024==0:log('scored',j+8,len(E))
    return np.concatenate(rows)
def compute(p,d,X):
    t,old,log=engine.gpu_entry(d,seconds=2400)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        hs,pos,mask,rot=prepare(t,net,X);ii=t.arange(8,device='cuda');traces={}
        for l in range(40):
            check_write(d,4*2**30)
            with net.block(l)as layer:
                if l<28:
                    for j,x in enumerate(hs):hs[j]=old.apply(layer,x,mask,rot)
                else:
                    if l==28:
                        ends=[x[ii,k,None,:].repeat(1,8,1)for x,k in zip(hs,pos)]
                        controls=[v.float()for v in ends]
                    nxt=[];meas=[]
                    for j,x in enumerate(hs):
                        last=pos[j];new=old.apply(layer,x,mask,rot)
                        y,info=terminal(t,net,layer,ends[j],x,mask,rot,last,ii,True,l)
                        require(t.equal(y[:,0],new[ii,last]),'natural layer '+str(l))
                        ends[j]=y;nxt.append(new)
                        if info is not None:meas.append(info)
                    if meas:
                        traces['native'+str(l)]=old.bits(t.cat(meas))
                        clean=traces['native'+str(l)]
                        require(np.array_equal(clean if l==28 else clean[:,0],X['detail']['clean'+str(l)]),'head')
                    layer.float();meas=[]
                    for j,x in enumerate(hs):
                        y,info=terminal(t,net,layer,controls[j],x.float(),mask,rot,pos[j],ii,False,l)
                        controls[j]=y
                        if info is not None:meas.append(info)
                    if meas:traces['fp'+str(l)]=t.cat(meas).cpu().numpy()
                    hs=nxt
                if l%4==0 or l>=27:log('B'+str(l),l+1,41)
        del hs,nxt
        E=t.cat(ends);ref=np.load(X['d']/'h40.npy',mmap_mode='r')
        raw=old.bits(E)
        require(np.array_equal(raw[:,:4],ref[:len(raw),:4]),'P4540 original 4')
        ctr=t.cat(controls)
        out=native_scores(t,net,E,log)
        require(np.allclose(out[:,:4,:11],X['L'][:,:4],rtol=0,atol=1e-5),'scores')
        np.savez(d/'bridge.npz',native=out,read=read8(t,net,E).cpu().numpy(),fp=read8(t,net,ctr).cpu().numpy(),**traces)
        np.save(d/'h40.npy',raw);np.save(d/'fp40.npy',ctr.cpu().numpy())
        log('done',41,41)
def execute(n,p,fn,X):
    with output(n,p) as d,engine.GpuLease():
        os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
        fn(p,d,X)
if __name__=='__main__':
    p=plan(SPEC,['bridge'],['law']);X=fields('eval')
    p.update(power=check_phase(.05,796,.20),inputs=sha(R/'eval/offline_plan.json'))
    require(p['power']['pass'] and len(set(X['meta']['family'][X['meta']['primary']]))==33,'plan')
    execute(sys.argv[1],p,compute,X)
