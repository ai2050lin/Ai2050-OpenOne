"""Post-hoc Q-by-name K/V experiment. Same name, paired focus. No changes outside B8..19."""
from p4570_gpu import *
TAGS=['E','KV','ownOff','ownOn','swapOff','swapOn']+['q'+str(i+1) for i in range(7)]+['mirrorOff','mirrorOn']
def spec(tag):
    p=plan(tag)
    f=ROOT70/'cross1/local/index.json'
    p['dependencies']['cross1']=sha(f)
    check(f.parent/'field.npz',jsonread(f)['files']['field.npz'])
    p['code'][Path(__file__).name]=sha(Path(__file__))
    p.update(design=dict(arms=TAGS,scope='Post hoc after KV-other vs final. Same 1336 rows. Offline 1h. F/E,KV and q7 replay. E name trajectories fixed. Only B8..19 suffix queries receive F name K/V, all other K/V are live. q1..7=isolated per destination, grouped q1..6 already in cross1. Not moving prefix KV.',
        Q='Clamp all suffix Q after RoPE at every B8..19 to E from same prompt, E from same name other focus, or reflection about own E, holding any non-name source and onward computation live. Pair each with or without F name KV. Verify name & suffix token IDs and positions identical in pair, differ in one prefix token only. Own off = E. Effects on all attention sources are possible.',
        test='Each cell centered 11-vector D=(on-off). Does switching Q move D toward D for the other focus? 1-SSE(Dswap-Dother)/SSE(Down-Dother), same for reflected Q. Clustered by family and genus equal. Positive lower bounds both forms vs own & mirror required, negative or zero fails. Report per-position G separately descriptive. Do not infer unique route or selection of true alias.'))
    return p
def runq(p,d):
    _,rows=b.inputs()
    for x,y in zip(rows[::2],rows[1::2]):
        need(x['pos']==y['pos'] and x['ids'][18:]==y['ids'][18:] and sum(a!=v for a,v in zip(x['ids'],y['ids']))==1,'input')
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=b.packed(t,net,old,rows)
        angle=tuple(t.nn.functional.pad(z[:,18:38].repeat(1,3,1),(0,0,0,4))for z in rot)
        blocks=[]
        for x,k,_ in batches:
            cut=b.maskset(t,k,m)[1]
            masks=[z[:,:,18:38].repeat_interleave(3,0)for z in (m,cut)]
            tail=b.pad(t,x)[:,None,18:38].expand(-1,3,-1,-1)
            blocks.append([x,k,b.positions(t,k,38)[0][:,18:,None],masks,[tail]])
        del batches
        log('prepared',1,42)
        shifts=[]
        for l in range(40):
            with net.block(l)as L:
                for j,r in enumerate(blocks):
                    s,k,slots,ms,branches=r
                    x=b.pad(t,s)
                    q,K,V=net.qkv(L,x,rot)
                    y=b.finish(t,L,x,b.masked_output(t,L,q,K,V,m))
                    r[0]=y[:,:s.shape[1]].contiguous()
                    ctx=(K.repeat_interleave(3,0),V.repeat_interleave(3,0))
                    if l==8:branches.extend([branches[0]]*4)
                    for i,h in enumerate(branches):
                        if l<8 or l>=20:
                            branches[i]=b.forward(t,net,L,h,angle,[ms[int(l<8)]],ctx,None)
                            continue
                        local=b.pad(t,h.flatten(1,2))
                        query,key,val=project(t,net,L,local,angle,ctx)
                        if i==0:
                            own=query[::3].clone()
                            swap=own[ii^1]
                            mirror=(2*own.float()-swap.float()).to(own.dtype)
                            col=t.arange(18,38,device='cuda')[None,None,:,None]
                            rel=col-k[:,6,None,None,None]
                            suffix=(rel>=0)&(rel<7)
                            name=t.nn.functional.pad(slots.squeeze(-1),(18,26))[:,None,:,None]
                            shifts.append(t.stack([((v.float()-own.float())*suffix).flatten(1).norm(dim=-1)for v in [swap,mirror]],1).cpu())
                        for z in range(3):
                            arm=3*i+z
                            if arm in [2,3,4,5,13,14]:
                                src=own if arm<4 else swap if arm<6 else mirror
                                query[z::3].copy_(t.where(suffix,src,query[z::3]))
                        off=b.masked_output(t,L,query,key,val,ms[0])
                        for v,c in [(key,K),(val,V)]:
                            v.copy_(t.where(name.repeat_interleave(3,0),c.repeat_interleave(3,0),v))
                        on=b.masked_output(t,L,query,key,val,ms[0])
                        for z in range(3):
                            arm=3*i+z
                            if arm in [1,3,5,14]:sel=suffix
                            elif 6<=arm<=12:sel=rel==arm-6
                            else:continue
                            off[z::3].copy_(t.where(sel,on[z::3],off[z::3]))
                        v=post(t,L,local,off)
                        branches[i]=(v+L.mlp(L.post_attention_layernorm(v)))[:,:60].reshape_as(h).contiguous()
                log('B'+str(l),l+2,42)
        h=t.cat([t.cat([q[ii,:,r[1][:,7]-18]for q in r[4]],1)for r in blocks])
        del blocks,branches,r
        score=b.p56.score56(t,net,h,log)
        prev=np.load(ROOT70/'cross1/local/field.npz')['score']
        need(np.isfinite(score).all() and np.array_equal(score[:,[0,1,2,12]],prev[:,[1,20,1,26]]),'E KV q7 replication')
        np.savez(d/'field.npz',score=score,norm=t.cat(shifts).reshape(12,1336,2).numpy())
        log('saving',42,42)
if __name__=='__main__':
    planq=spec(sys.argv[-1])
    b.gpu.__globals__['D']=ROOT70
    b.gpu(planq,runq)
