"""One stream for natural early features, target head outputs and B34 counterfactuals.
Signal at the answer column is always computed at the last visible token.
"""
from p4507_base import *
import p4507_mediation as md,p4506_terminal as tr,p4506_value as layout6
LAYERS=[19,21,22,23,25,27]
SITES=['name','part','end','qP','qE','kN','vN','kP','vP','massPN','massEN','massEP','readPN','readEN','readEP']
def features(t,net,layer,raw,angles,mask,sel,p):
    # Sources before RoPE have no imposed positional rotation. The write path
    # and its softmax include the actual RoPE of the model.
    att=layer.self_attn;h=layer.input_layernorm(raw)
    def mean(x):
        weight=sel.float()/sel.sum(1,keepdim=True)
        return (weight[:,:,None]*x.flatten(2).float()).sum(1).to(raw.dtype)
    Q=att.q_norm(att.q_proj(h).reshape(8,64,40,128))
    K=att.k_norm(att.k_proj(h).reshape(8,64,8,128))
    V=att.v_proj(h).reshape(8,64,8,128)
    q,k=net.rotate(Q.transpose(1,2),K.transpose(1,2),*angles)
    q=q[:,:,[p,63]].float();k=k.repeat_interleave(net.G,1).float()
    v=V.transpose(1,2).repeat_interleave(net.G,1).float()
    w=((q@k.transpose(-2,-1))*att.scaling).masked_fill(~mask[:,:,[p,63]],-t.inf).softmax(-1)
    name=w*sel[:,None,None,:]
    part=w[:,:,1:2,p:p+1]
    read=name@v;pv=part*v[:,:,p:p+1]
    vals=[mean(raw),raw[:,p],raw[:,-1],Q[:,p],Q[:,-1],mean(K),mean(V),K[:,p],V[:,p],
        name[:,:,0].sum(-1),name[:,:,1].sum(-1),part,read[:,:,0],read[:,:,1],pv]
    return [v.reshape(8,-1).contiguous().to(raw.dtype) for v in vals]
def write_features(t,old,D,l,buf):
    z={k:old.bits(t.cat(v)) for k,v in zip(SITES,zip(*buf))}
    for k in ['name','vN','kN']:
        need(np.array_equal(z[k],z[k][np.arange(N)^4]),'before part: '+k)
    np.savez(D/f'B{l}.npz',**z)
@threadpool_limits.wrap(limits=3)
def trace(D,q):
    rows=testrows(q);cut,part=layout6.layout(q)
    nmask,other,lens=masks99(q)
    for i,r in enumerate(rows):
        need(np.array_equal(np.where(nmask[i])[0],np.array(r['spans']['N'])+64-len(r['ids'])) and
             cut[i]<=part[i]<63,'causal positions')
    np.savez(D/'positions.npz',name=nmask,part=part,length=lens)
    t,old,log=runner07(D)
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,rows)
        need(net.G==5 and net.H==40,'snapshot architecture')
        pa=t.arange(8,device='cuda')^2
        masks=t.tensor(nmask,device='cuda')
        ends=[]
        for l in range(40):
            budget07(D);cache=[];un=[];uf=[];capture=[];heads=[]
            if l==28:X=t.cat(ends).float().contiguous()
            with net.block(l) as layer:
                att=layer.self_attn
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j];ix=slice(8*j,8*j+8)
                    if l in LAYERS:
                        capture.append(features(t,net,layer,raw,rot,mask,masks[ix],int(part[j*8])))
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<23:
                        if l==22:
                            a=states[j][:,-1]
                            ends.append(t.cat([a[:,None].expand(-1,16,-1),a[pa,None].expand(-1,16,-1)],1))
                        continue
                    y=ends[j];Q,K,V=net.qkv(layer,raw,rot)
                    H=tr.attend(t,att,mask,*tr.terminal(t,net,layer,y,rot),K,V)
                    reference=None
                    if l in HEAD:
                        allheads=t.nn.functional.scaled_dot_product_attention(Q,K,V,attn_mask=mask,scale=att.scaling)
                        natural=allheads[:,:,-1].reshape(8,5120)
                        need(t.equal(H[:,0],natural),'natural head anchor')
                        reference=natural[pa].contiguous();base=128*HEAD[l]
                        # At B30, capture free and treated before clamping B30.
                        heads.append(H[:,[0,1,16,17],base:base+256].clone())
                        md.pin(t,H,l,reference)
                        del allheads
                    if l>=28:cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),reference))
                    x=tr.pack(t,y)+att.o_proj(tr.pack(t,H))
                    ends[j]=md.forward(t,layer,x,l,un)[:,:32].contiguous()
                    if l<39:need(t.equal(ends[j][:,0],states[j][:,-1]),'natural replay')
                if capture:write_features(t,old,D,l,capture);capture.clear()
                if heads:np.save(D/f'head{l}.npy',old.bits(t.cat(heads)))
                if l>=28:
                    native=t.cat(ends)
                    X=md.extend(t,net,layer.float(),X,meta,cache,l,uf)
                    need(t.isfinite(X).all(),'finite')
                    cache.clear()
                if l==34:md.export(t,old,D,un,uf)
                if l%4==0 or l>=19:log('B'+str(l),l+1,41)
        tr.finish(D,t,net,native,X);log('done',41,41)
