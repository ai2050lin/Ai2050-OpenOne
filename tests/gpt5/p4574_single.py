"""Follow-up: cut each B12 unit separately on evaluation families only."""
from p4574_gpu import *
FIRST=OUT/'neuron1/local'
def singles(p,d):
    _,rows=b.inputs()
    ids=np.flatnonzero(np.repeat(b.kernel()['fold']>=3,4))
    ref=np.load(FIRST/'field.npz')
    sel=ref['units'][12]
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=b.packed(t,net,old,[rows[i]for i in ids])
        angle=tuple(t.nn.functional.pad(z[:,18:38].repeat(1,3,1),(0,0,0,4))for z in rot)
        mask=[m[:,:,18:38].repeat_interleave(3,0)]
        log('ready',1,42)
        dose=[]
        for l in range(40):
            with net.block(l) as L:
                for j,r in enumerate(batches):
                    s,k,branches=r
                    x=b.pad(t,s);q,K,V=net.qkv(L,x,rot)
                    if l>12:
                        ctx=(K.repeat_interleave(3,0),V.repeat_interleave(3,0))
                        for i,h in enumerate(branches):
                            branches[i]=b.forward(t,net,L,h,angle,mask,ctx,None)
                    att=b.masked_output(t,L,q,K,V,m)
                    post=x+L.self_attn.o_proj(att.transpose(1,2).reshape(8,64,5120))
                    n=L.post_attention_layernorm(post)
                    z=L.mlp.act_fn(L.mlp.gate_proj(n))*L.mlp.up_proj(n)
                    y=post+L.mlp.down_proj(z)
                    r[0]=y[:,:s.shape[1]].contiguous()
                    if l==12:
                        z0=z[ii,k[:,6]][:,sel].float()
                        need(np.array_equal(z0.cpu().numpy(),ref['rec'][12,ids[8*j:8*j+8],:,0]),'z replay')
                        move=z0[:,:,None]*L.mlp.down_proj.weight[:,sel].float().T
                        size=move.norm(dim=-1,keepdim=True)
                        move[:,16:]*=size[:,:16]/size[:,16:].clamp_min(1e-20)
                        move=t.cat([move[:,:1]*0,move],1)
                        tail=y[:,18:38,None].expand(-1,-1,33,-1).clone()
                        v=k[:,6]-18;base=tail[ii,v].float()
                        tail[ii,v]=(base-move).bfloat16()
                        dose.append((tail[ii,v].float()-base).norm(dim=-1).cpu())
                        r[2]=[a.contiguous()for a in tail.transpose(1,2).split(3,1)]
                log('B'+str(l),l+2,42)
        h=t.cat([t.cat([v[ii,:,r[1][:,7]-18]for v in r[2]],1)for r in batches])
        score=b.p56.score56(t,net,h,log)
        np.savez(d/'single.npz',score=score,dose=t.cat(dose).numpy(),ids=ids)
        need(np.array_equal(score[:,:2],ref['score'][ids][:,[0,6]]),'F and top1 replay')
        log('saved',42,42)
if __name__=='__main__':
    p=plan74(sys.argv[-1])
    check(FIRST/'field.npz',jsonread(FIRST/'index.json')['files']['field.npz'])
    p['code'][Path(__file__).name]=sha(Path(__file__))
    p['design'].update(arms=['F']+list(range(32)),intervention='Exploratory follow-up after group run. P4560 folds 3..4 only. Fixed 16 B12 q1 candidates and 16 paired controls removed individually. Match each control projected dose before BF16. Report centered 11-color MSE, paired focus dot product and within-genus centered counterpart, family bootstrap. Require positive simultaneous lower bounds across forms vs control by Bonferroni before nominating a functional unit. No selection on this run.',first=sha(FIRST/'index.json'))
    b.gpu.__globals__['D']=OUT
    b.gpu(p,singles)
