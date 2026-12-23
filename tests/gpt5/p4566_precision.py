"""Post-hoc numerical control. Frozen natural BF16 prefix, FP32 continuation of final query from B12 post-O."""
from p4566_gpu import *
from p4541_bridge import read8
import copy
def run32(p,d):
    raw=jsonread(DIR/'material.json')
    oldidx=jsonread(DIR/'cuda1/local/index.json')
    check(DIR/'cuda1/local/field.npz',oldidx['files']['field.npz'])
    source=np.load(DIR/'cuda1/local/field.npz')
    ids=np.array([i for i,v in enumerate(raw['rows'])if v['panel']!='open'])
    need(len(ids)==2296,'cases')
    remap=np.full(3960,-1);remap[ids]=np.arange(len(ids))
    donors=remap[np.asarray(raw['donors'])[ids]]
    need((donors>=0).all(),'donor')
    rows=[raw['rows'][i] for i in ids]
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        blocks,m,rot=b.packed(t,net,old,rows)
        ii=t.arange(8,device='cuda')
        log('ready',1,42)
        for l in range(40):
            with net.block(l)as L:
                if l>=12:F=copy.deepcopy(L).float().eval()
                parts=[]
                for item in blocks:
                    x,k,u=item;h=b.pad(t,x)
                    last=k[:,7]
                    if l<12:y=old.apply(L,h,m,rot)
                    elif l==12:
                        y,_,_,entry=observation(t,net,L,h,m,rot,k,ii,l)
                        parts.append((entry[0],entry[1].float()))
                    else:
                        q0,k0,v0=net.qkv(L,h,rot)
                        ori=b.masked_output(t,L,q0,k0,v0,m)
                        y=b.finish(t,L,h,ori)
                        cos=tuple(v[ii,last].float()[:,None].expand(-1,32,-1)for v in rot)
                        q1,k1,v1=net.qkv(F,u,cos)
                        # Matmul against the unmodified prefix; exactly one independent self logit per arm.
                        dot=q1@k0.float().transpose(2,3)
                        dot.masked_fill_(t.arange(64,device='cuda')[None,None,None,:]>=last[:,None,None,None],-t.inf)
                        score=t.cat([dot,(q1*k1).sum(-1,keepdim=True)],-1)
                        pr=(score*L.self_attn.scaling).softmax(-1)
                        att=pr[...,:64]@v0.float()+pr[...,64:]*v1
                        post=u+F.self_attn.o_proj(att.transpose(1,2).reshape(8,32,5120))
                        item[2]=post+F.mlp(F.post_attention_layernorm(post))
                    item[0]=y[:,:x.shape[1]].contiguous()
                if l==12:
                    ref=t.tensor(donors,device='cuda')
                    own=t.cat([x[:,0]-x[:,7]for _,x in parts])
                    energy=[]
                    for j,(h,v)in enumerate(parts):
                        sl=slice(j*8,j*8+8)
                        def unit(a):return a/norm(a).clamp_min(1.e-15)[...,None]
                        v[:,23:26]=v[:,7:8]+unit(own[ref[sl]])*norm(own[sl])[:,None,None]
                        changes=v[:,[7,14]]-v[:,:1]
                        dose=norm(changes).amin(1)
                        v[:,26:29]=v[:,:1]+unit(t.cat((changes,t.randn_like(changes[:,:1])),1))*dose[:,None,None]
                        energy.append(t.cat([norm(v-v[:,:1]),norm(v[:,23:26]-v[:,7:8]),dose[:,None]],1))
                        post=h.float()[:,None]+v
                        blocks[j][2]=post+F.mlp(F.post_attention_layernorm(post))
                    power=t.cat(energy).cpu().numpy()
                    need(np.array_equal(power[:,:8],source['power'][ids,:8]) or np.allclose(power[:,:8],source['power'][ids,:8],atol=1e-6),'same cuts')
                    need(np.allclose(power[:,26:29],power[:,35:36],atol=1e-6,rtol=1e-5),'same dose')
                    need(np.allclose(power[:,32:35],power[:,7:8],atol=1e-6,rtol=1e-5),'same rescue')
                    del parts,own
                if l>=12:
                    del F
                    for j in [0,len(blocks)-1]:
                        state=blocks[j][2]
                        need(t.equal(state[:,0],state[:,22]),'self')
                log('B'+str(l),l+2,42)
        real=t.cat([x[ii,k[:,7]]for x,k,u in blocks])
        ref=b.native_scores(t,net,real[:,None],lambda *x:None)[:,0,:11]
        need(np.array_equal(ref,source['score'][ids,0]),'native verification')
        scores=t.cat([read8(t,net,u)for x,k,u in blocks]).cpu().numpy()
        need(np.isfinite(scores).all() and np.array_equal(scores[:,[0,6,5,3,0]],scores[:,[22,19,20,21,30]]),'positive controls')
        np.savez(d/'field.npz',score=scores,power=power,ids=ids)
        log('saving',42,42)
if __name__=='__main__':
    tag='precision'
    plan=config(tag)
    plan['code']['p4566_gpu.py']=sha(Path(__file__).with_name('p4566_gpu.py'))
    plan['dependencies']['native']=sha(DIR/'cuda1/local/index.json')
    plan['design'].update(extra='Post-hoc diagnostic after seeing primary joint changes similar to active, nonlinear error ratio about four and 110/960 eligible dose rows. This does not supersede the BF16 model. Same native B12 O deltas. Sum residual and continue only final query in FP32, fixed BF16 checkpoint weights converted in RAM, FP32 attention over frozen native BF16 earlier keys and values with updated self and original BF16 phase. All 960 labeled plus 1336 flower rows. Re-match doses without BF16 rounding. Same estimands, report unfiltered and overlap with original. Compare shift and nonadditivity within each precision separately. Do not compare raw logits across precisions as causal effects.')
    b.D=DIR
    b.gpu(plan,run32)
