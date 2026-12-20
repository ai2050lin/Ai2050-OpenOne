"""Training-only localized source sensitivity at natural terminal query, grouped by head and gated unit."""
from p4545_base import *
SPEC=dict(SCOPE45,cuda=True,seconds=900,
 design='Natural terminal in each B4..11 separately. All earlier positions donated with Q and self K,V unchanged. Allocate signed projection on total direct O difference to 40 heads. Average weighted by genus with per-row total across-layer direct O power as denominator. For each block project the z=SiLU(gate)*up changes via down onto the induced MLP write; normalize by total MLP difference squared at that block per row. Controls based on natural activation and layer-matched random. No future logits or color labels. FP32 attribution on BF16 signals; separate from later causal arms.',
 thresholds='Preselect 1, 8 and 32 heads by pooled signed fraction, 256 units per block by mean signed fraction. Freeze layer counts for matched random and amplitude controls. Keep 320-head measurements; no search for sizes after observing results.')
def run(p,d,ids,weights):
    t,old,log=engine.gpu_entry(d,seconds=900)
    end=descriptors(ids)[0]
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        hs,pos,mask,rot=prepare(t,net,dict(meta=dict(qid=ids)))
        ii=t.arange(8,device='cuda');pair=ii^1
        at=t.tensor(end,device='cuda')
        values={};units=[];ref=[];log('dev',0,12)
        for l in range(12):
            with net.block(l)as layer:
                rows=[];sc=t.zeros((2,17408),device='cuda',dtype=t.float64)
                for j,x in enumerate(hs):
                    if l>=4:
                        sl=slice(j*8,j*8+8);k=at[sl]
                        att=layer.self_attn
                        q,key,v=net.qkv(layer,x,rot)
                        key1=key[pair];v1=v[pair]
                        key1[ii,:,k]=key[ii,:,k];v1[ii,:,k]=v[ii,:,k]
                        def read(k0,v0):
                            h=t.nn.functional.scaled_dot_product_attention(q,k0,v0,attn_mask=mask,scale=att.scaling)
                            return h[ii,:,k].flatten(1)
                        h=read(key,v);g=read(key1,v1)
                        O=att.o_proj.weight.float();delta=g.float()-h.float()
                        out=delta@O.T
                        amount=(delta*(out@O)).view(8,40,128).sum(-1)
                        rows.append(t.stack([amount,sq(h.float().view(8,40,128)),sq(delta.view(8,40,128))],2))
                        z=layer.post_attention_layernorm(x[ii,k][:,None]+att.o_proj(pad(t,t.stack([h,g],1)))[:,:2])
                        mlp=layer.mlp;z=pad(t,z)
                        f=(mlp.act_fn(mlp.gate_proj(z))*mlp.up_proj(z))[:,:2].float()
                        dz=f[:,1]-f[:,0];down=mlp.down_proj.weight.float()
                        dm=dz@down.T;u=dz*(dm@down)/sq(dm).clamp_min(1.e-10)[:,None]
                        w=t.tensor(weights[sl],device='cuda')[:,None]
                        sc[0]+=(u*w).sum(0);sc[1]+=(f[:,0].square()*w).sum(0)
                    if l<11:hs[j]=old.apply(layer,x,mask,rot)
                if l>=4:
                    ref.append(t.cat(rows).cpu().numpy());units.append(sc.cpu().numpy())
                log('B'+str(l),l+1,12)
        mm=np.stack(units)
        require(np.isfinite(mm).all()and abs(mm[:,0].sum(1)-1).max()<.005,'projection')
        np.savez(d/'dev.npz',units=mm,heads=np.stack(ref,1),ids=ids,w=weights)
        log('done',12,12)
if __name__=='__main__':
    p=protocol('discover',SPEC,['discover'],['panel'])
    ids,w=dev();p.update(ids=ids.tolist(),families=sorted(set(split()[1])))
    gpu(p,run,ids,w)
