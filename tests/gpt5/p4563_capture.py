"""All-block native BF16 atlas and fixed pair knockouts. Separate name end and last query position."""
from p4563_base import *
from p4557_gates import nonlinear
def run(p,d):
    rows=read(D/'material/local/bank.json')['rows'];n=len(rows)
    require(n==2648,'alignment')
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        b,m,rot=packed(t,net,old,rows);ii=t.arange(8,device='cuda')
        blocks=[];sums=[]
        fo=1336
        headsets={0:[[14,10],[18,12]],2:[[19,16],[15,28]]}
        for j,(x,k,_)in enumerate(b):
            name=positions(t,k,x.shape[1])[0]
            sums.append((x.float()*name[...,None]).sum(1))
            loc=k[:,[5,7]]
            c=t.arange(64,device='cuda')[None,None,None,:]
            src=(c>=k[:,None,None,4,None])&(c<=k[:,None,None,5,None])&(c<loc[:,None,:,None])
            blocks.append([x,k,loc,src,maskset(t,k,m)[1],[x,x]if 8*j>=fo else []])
        del b
        ref=prev61.field('heads')['score'];route=t.empty((40,n,2,40,3),device='cuda')
        emb=t.cat(sums).cpu().numpy();np.save(d/'embedding.npy',emb)
        require(np.allclose(emb[:fo],np.load(SRC59/'retest/local/names0.npy',mmap_mode='r')[bank()[2],0],rtol=1e-6,atol=1e-5),'embedding')
        log('prepared',1,41)
        for l in range(40):
            check_write(d,(40-l)*500*2**20)
            with net.block(l)as layer:
                hidden=[];gates=[];act=[]
                for j,block in enumerate(blocks):
                    x,k,loc,src,cut,variants=block
                    h=pad(t,x);w=x.shape[1];pos=(ii[:,None],loc)
                    q,K,V=net.qkv(layer,h,rot)
                    att=masked_output(t,layer,q,K,V,m)
                    post=h+project(att,layer)
                    mlp=layer.mlp
                    inp=layer.post_attention_layernorm(post)
                    pre=mlp.gate_proj(inp);a=mlp.act_fn(pre);up=mlp.up_proj(inp);z=a*up
                    y=post+mlp.down_proj(z)
                    if j==0 or j==fo//8:require(t.equal(y,old.apply(layer,h,m,rot)),'native')
                    block[0]=y[:,:w].contiguous()
                    hidden.append(h[pos]);gates.append(pre[pos]);act.append(z[pos])
                    Q=q.transpose(1,2)[pos].transpose(1,2).float()
                    dot=Q@K.float().transpose(2,3)*layer.self_attn.scaling
                    prob=dot.masked_fill(t.arange(64,device='cuda')[None,None,None,:]>loc[:,None,:,None],-t.inf).softmax(-1)
                    P=prob*src
                    mass=P.sum(-1);value=(P@V.float()).norm(dim=-1)
                    norm=att.transpose(1,2)[pos].float().norm(dim=-1)
                    route[l,8*j:8*j+8]=t.stack([mass.transpose(1,2),value.transpose(1,2),norm],-1)
                    for aidx,state in enumerate(variants):
                        t0=pad(t,state)
                        if l in headsets:
                            qkv=net.qkv(layer,t0,rot);z0=masked_output(t,layer,*qkv,m)
                            idx=headsets[l][aidx];repl=masked_output(t,layer,*qkv,cut)
                            z0[:,idx]=repl[:,idx]
                            changed=finish(t,layer,t0,z0)
                        else:changed=old.apply(layer,t0,m,rot)
                        variants[aidx]=changed[:,:w].contiguous()
                raw=freeze(t,t.cat(act))
                if 8<=l<20:
                    parent=np.load(SRC60/'early/local'/('z'+str(l)+'.npy'),mmap_mode='r')
                    require(np.array_equal(raw[:fo,0],parent[:,0]),'P4560 natural z')
                for key,v in [('gate',freeze(t,t.cat(gates))),('z',raw),('hs',freeze(t,t.cat(hidden)))]:
                    np.save(d/(key+str(l)+'.npy'),v)
                log('B'+str(l),l+1,41)
        np.save(d/'hs40.npy',freeze(t,t.cat([x[ii[:,None],loc]for x,k,loc,*_ in blocks])))
        natural=t.cat([x[ii,k[:,7]]for x,k,*_ in blocks])
        other=t.cat([t.stack([v[ii,k[:,7]]for v in group],1)for _,k,_,_,_,group in blocks if group])
        del blocks
        f=native_scores(t,net,natural[:,None],log)[:,0]
        extra=p56.score56(t,net,other,log)
        require(np.array_equal(f[:fo],ref[:,0]),'P4561 natural')
        arms=read(prev61.D/'heads/offline_plan.json')['design']['arms']
        pooled=np.concatenate([ref[:,[arms.index('cut02_pair'),arms.index('cut02_ctrl')]],extra])
        mono=np.array([r['pos'][4]==r['pos'][5] for r in rows])
        require((pooled[mono]==f[mono,None]).all(),'one piece no-op')
        arrays=dict(score=np.concatenate([f[:,None],pooled],1),route=route.cpu().numpy())
        require(all(np.isfinite(z).all()for z in arrays.values()),'finite')
        log('saving',41,41);np.savez(d/'field.npz',**arrays)
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,budgetMiB=23000,arms=['F','cut02_pair','cut02_ctrl'],
        scope='2648 English implicit prompts: 1336 P4561,160 P4440,832 P4455 unlabelled,320 P4456. Same snapshot; compare within panel, separate baseline errors. P4561 previously reused cuts, new B0/2 frozen joint name-edge cut and same-count active control on remaining 1312. No intervention with answer-dependent selection.',
        method='All 40 blocks: at last name and question token keep raw hs, gate preactivation and SiLU(g)*up in BF16. Per head mass to strictly earlier name pieces, norm of their attention weighted V before O and norm of actual SDPA output. FP32 QK reconstructed. Native sum over input name. Bit controls native F, former z, no-op singleton. Purpose is observation not identifying a memory slot.',
        decision='Within source compare candidate-control error on same F-correct questions, collateral/gains. Compare same object across parts after the name vs parts before the name as causal visibility check, and true vs matched wrong species with both focuses. Continuous shared response = sum min of per-unit normalized squared product shares, all units. Resample whole owner (flower family) for comparisons. Require positive lower bound before claiming directional difference. Keep per-type counts and coverage, no steering or edit claims.')
    gpu(protocol('capture',spec,['capture'],['material']),run)
