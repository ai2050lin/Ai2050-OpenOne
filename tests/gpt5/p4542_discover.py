"""Layer and head discovery from other families. Freeze without testing P4541 intervention scores."""
from p4542_base import *
SPEC=dict(scope='Discovery alone: P4534 clean development, alias order NP2. 766 within-genus equal length, identical end-token pairs, 299 species, 44 genera, 25 families. No calibration from the intervention pool. Frozen candidate, not a blind test.',
 score='For each B4..11 receiver name end keep its own native Q and own current K,V. Measure head diff when only causal prefix K,V come from peer. Project through true O columns onto normalized direction (peer minus own hs12)/||difference||^2. Equal genus mean signed, both directions. Select two heads per layer, no threshold tuning. Best individual highest signed value. Compare with two heads with largest clean ||o_head||*||W_O head||_F per layer and two uniform random outside candidates (seed 4542). Record energy and projection separately; no use of colors to choose directions.',
 control='Original BF16 hs0,4,8,12 name-end states must be exact. Perturbations measured on clean recipient separately at each block. Fixed other-family inventory. No predictions about causality from ranking. 900 seconds.',
 test='Subsequent causal arms in P4541 matched cohort. Target W=all B4..11 prefix switches. Evaluate both selection sufficiency and removal, K vs V, raw changed-token positions vs identical positions, E vs h-E. Genus weighted R vs W using whole family bootstrap, native and read-FP32 11 centered scores. Candidate transfer requires both order lower>.5 and >random and amplitude on primary alias pairs, complement upper<.5, report same signs in value recovery. No single head claim by ranking.')
def main(p,d,roster0):
    ids=roster0.ravel();ids=np.r_[ids,ids[:(-len(ids))%8]]
    ends=descriptors(ids)[0];u,inv=np.unique(ids,return_inverse=True);up=np.r_[u,u[:(-len(u))%8]]
    ref={l:oldstates(up,l)for l in [0,4,8,12]}
    t,old,log=engine.gpu_entry(d,seconds=900)
    with t.inference_mode():
        net=old.Stream(p['snapshot'])
        hs,pos,mask,rot=prepare(t,net,dict(meta=dict(qid=up)))
        b=t.tensor(ends,device='cuda');jobs=t.tensor(inv,device='cuda');ii=t.arange(8,device='cuda')
        docs=meta()[1];end=t.tensor([docs[i]['pos'][0] for i in up],device='cuda')
        hd=t.from_numpy(ref[12]).view(t.bfloat16).cuda()[jobs].float()
        diff=hd[t.arange(len(ids),device='cuda')^1]-hd
        require(diff.norm(dim=1).min()>0,'zero target')
        axes=diff/diff.square().sum(1,keepdim=True)
        amounts=[];stim=[];writes=[];step=[]
        for l in range(13):
            table=t.cat(hs)
            if l in ref:
                require(np.array_equal(old.bits(table[t.arange(len(up),device='cuda'),end]),ref[l]),'endpoint '+str(l))
            if l==12:break
            with net.block(l)as layer:
                if l>=4:
                    m=layer.self_attn
                    shapes=[];sent=[]
                    for start in range(0,len(ids),8):
                        sl=slice(start,start+8);k=b[sl];x=table[jobs[sl]]
                        q,K,V=net.qkv(layer,x,rot)
                        def att(keys,values):
                            out=t.nn.functional.scaled_dot_product_attention(q,keys,values,attn_mask=mask,scale=m.scaling)
                            return out[ii,:,k]
                        natural=att(K,V)
                        def prefix(s):
                            other=s[ii^1]
                            other[ii,:,k]=s[ii,:,k]
                            return other
                        shapes.append(natural);sent.append(att(prefix(K),prefix(V)))
                    O=m.o_proj.weight.float();base=t.cat(shapes).float();chg=t.cat(sent).float()-base
                    u0=(axes@O).view(-1,40,128)
                    amounts.append((chg*u0).sum(2));stim.append(base.norm(dim=2)*O.view(5120,40,128).square().sum((0,2)).sqrt())
                    writes.append(chg.norm(dim=2));step.append(((chg.flatten(1)@O.T)*axes).sum(1))
                    del O,base,chg,shapes,sent
                for j,x in enumerate(hs):hs[j]=old.apply(layer,x,mask,rot)
            log('B'+str(l),l+1,13)
        n=roster0.size
        values={key:t.stack(v,1)[:n].cpu().numpy()for key,v in [('effect',amounts),('stim',stim),('energy',writes),('sum',step)]}
        require(np.max(abs(values['effect'].sum(2)-values['sum']))<1e-4,'O consistency')
        np.savez(d/'head.npz',ids=ids[:n],**values);log('done',13,13)
if __name__=='__main__':
    rp,f,g=split()
    p=protocol(sys.argv[1],SPEC,['discover']);p.update(ids=rp.tolist(),families=sorted(set(f)),genera=sorted(set(g)))
    gpu(p,main,rp)
