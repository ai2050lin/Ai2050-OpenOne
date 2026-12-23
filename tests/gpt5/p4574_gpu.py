"""Qwen3 B0..19 exact native products at first delimiter. B12 interventions."""
from p4570_gpu import *
OUT=P/'p4574'
H70='e3bb78e6bd79dd272ee37cc8980b913b4e09d735a3b19ee4524f2ebc77dabd8a'
ARMS74=['F','cut','matched','focus','alias','wrong','one','namePair','roll']
def plan74(tag):
    p=prepare(tag)
    check(ROOT70/'final.json',H70)
    for key,h in jsonread(ROOT70/'final.json')['files'].items():
        if key.startswith('frontend/'):
            dst=OUT/'prior'/key
            if not dst.exists():
                check(ROOT/key,h)
                dst.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(ROOT/key,dst)
            check(dst,h)
    for name in ('p4570_gpu.py','p4574_gpu.py'):
        p['code'][name]=sha(Path(__file__).with_name(name))
    p.update(phase=4574,parent=H70)
    p['design']=dict(arms=ARMS74,scope='Offline CUDA Qwen3-14B 1h. 334 prior plants, two forms x two focus contexts. No blind claim. P4560 whole-family split discovery folds 0..2, evaluation 3..4.',
        selection='At first newline after name B0:19, rank all 17408 products z per layer by smaller of two form-specific focus correlations after within-genus centering. Top16 among upper half by discovery RMS, nearest log RMS and down column norm controls without replacement. Compare mean correlation vs controls, matched alias vs same genus gold wrong on evaluation families.',
        source='At fixed attention and RMS denominator split residual, prefix, earlier name, last, self, rounding remainder. C_ab=sigmoid(g)*g_a*u_b. Track BF16 product error separately. Algebraic not causal.',
        intervention='Only B12 first delimiter, additive FP32 Wdown changes relative to BF16 natural residual, cast back. cut selected, matched active direction rescaled per prompt, rescue with opposite context or opposite name same context vs matched wrong, top one removal, remove name x name terms, rotated equal dose. Compare centered 11 logits SSE to natural. Require family bootstrap lower bound >0 cut minus each control and wrong minus alias and cut minus focus on each form for selective causal claim. Exclude unmatched only in alias comparison. Pointwise 4000. Log realized doses.',
        forecast='P4572 opened. Sum H8 minus exact name E sum. Train genus grouped ridge. Compare averaged per-name MSE on 142 x2 with train mean, length, genus, last, stable trigrams. Separate centered color scores and full increment. Compare order-sensitive pooled keys to sum. Need paired genus bootstrap superiority to all on both forms for stable prediction, within-genus paired owner permutation p with identities, separate contrasts. No re-use as blind.')
    return p

def corr(z,sub,ids):
    x=z.reshape(334,2,2,-1)[ids].astype('f8')
    gen=np.array([s['genus']for s in sub])[ids]
    for g in np.unique(gen):
        mask=gen==g
        x[mask]-=x[mask].mean(0)
    a,c=x[:,:,0],x[:,:,1]
    return (a*c).sum(0)/np.maximum(((a*a).sum(0)*(c*c).sum(0))**.5,1e-18)

def rank(z,sub,tr,dn):
    cc=corr(z,sub,tr)
    rms=np.sqrt((z.reshape(334,4,-1)[tr]**2).mean((0,1)))
    order=np.argsort(-cc.min(0),kind='stable')
    sel=order[rms[order]>=np.median(rms)][:16].tolist()
    feat=np.log(np.maximum(np.stack([rms,dn],1),1e-12))
    for i in sel[:]:
        cost=((feat-feat[i])**2).sum(1)
        cost[sel]=np.inf
        sel.append(int(cost.argmin()))
    return sel,np.vstack([cc,rms,dn])

def sources(t,L,x,q,K,V,k,ii,post):
    ix=k[:,6];cols=t.arange(64,device='cuda')
    query=q.transpose(1,2)[ii,ix].float()
    a=((query[:,:,None]@K.float().transpose(2,3))*L.self_attn.scaling).masked_fill(cols>ix[:,None,None,None],-t.inf).softmax(-1)
    last=k[:,5:6]
    mask=t.stack([(cols<18).expand(8,-1),(cols>=18)&(cols<last),cols==last,cols==ix[:,None]],1)
    parts=((a*mask[:,None])@V.float()).transpose(1,2).reshape(8,4,5120)
    src=t.cat([x[ii,ix,None].float(),parts@L.self_attn.o_proj.weight.float().T],1)
    n=L.post_attention_layernorm
    scale=n.weight.float()*t.rsqrt(post[ii,ix].float().square().mean(-1,keepdim=True)+n.variance_epsilon)
    return src*scale[:,None]

def run74(p,d):
    sub,rows=b.inputs()
    kernel=b.kernel();tr=kernel['fold']<3
    ids=np.arange(1336);wrong=kernel['wrong'][ids//4]*4+ids%4
    need(all(r['pos'][6]==r['pos'][5]+1 and r['ids'][r['pos'][6]]==198 for r in rows),'delimiter')
    t,old,log=b.entry(d)
    records=[];stats=[];picked=[];doses=[]
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=b.packed(t,net,old,rows)
        angle=tuple(t.nn.functional.pad(z[:,18:38].repeat(1,3,1),(0,0,0,4))for z in rot)
        mask=[m[:,:,18:38].repeat_interleave(3,0)]
        log('ready',1,42)
        for l in range(40):
            with net.block(l) as L:
                raw=[];parts=[]
                for r in batches:
                    s,k,branches=r
                    x=b.pad(t,s);q,K,V=net.qkv(L,x,rot)
                    if l>12:
                        ctx=(K.repeat_interleave(3,0),V.repeat_interleave(3,0))
                        r[2]=[b.forward(t,net,L,h,angle,mask,ctx,None) for h in branches]
                    att=b.masked_output(t,L,q,K,V,m)
                    post=x+L.self_attn.o_proj(att.transpose(1,2).reshape(8,64,5120))
                    n=L.post_attention_layernorm(post)
                    g=L.mlp.gate_proj(n);u=L.mlp.up_proj(n)
                    z=L.mlp.act_fn(g)*u
                    y=post+L.mlp.down_proj(z)
                    r[0]=y[:,:s.shape[1]].contiguous()
                    if l<20:
                        raw.append(t.stack([v[ii,k[:,6]] for v in (z,g,u)],1))
                        parts.append(sources(t,L,x,q,K,V,k,ii,post))
                if l<20:
                    allv=t.cat(raw)
                    Z=allv[:,0].float().cpu().numpy()
                    dn=L.mlp.down_proj.weight.float().norm(dim=0).cpu().numpy()
                    sel,stats0=rank(Z,sub,tr,dn)
                    picked.append(sel)
                    np.save(d/f'z{l}.npy',allv[:,0].contiguous().view(t.uint16).cpu().numpy())
                    stats.append(np.vstack([stats0,corr(Z,sub,~tr)]))
                    src=t.cat(parts)
                    rec=[allv[:,0,sel,None].float()]
                    for branch,proj in enumerate((L.mlp.gate_proj,L.mlp.up_proj),1):
                        h=src@proj.weight[sel].float().T
                        rec.append(t.cat([h,(allv[:,branch,sel].float()-h.sum(1))[:,None]],1).transpose(1,2))
                    rec=t.cat(rec,2)
                    records.append(rec.cpu().numpy())
                    if l==12:
                        W=L.mlp.down_proj.weight[:,sel].float()
                        def write(z):return z@W[:,:16].T
                        a=rec[:,:16];val=a[:,:,0];remove=write(val)
                        control=rec[:,16:,0]@W[:,16:].T
                        control*=remove.norm(dim=1,keepdim=True)/control.norm(dim=1,keepdim=True).clamp_min(1e-20)
                        pair=a[:,:,1:7].sum(-1).sigmoid()*a[:,:,3:5].sum(-1)*a[:,:,9:11].sum(-1)
                        delta=t.stack([remove*0,-remove,-control,write(val[ids^1]-val),write(val[ids^2]-val),
                            write(val[wrong^2]-val),-val[:,:1]*W[:,0],-write(pair),-remove.roll(113,1)],1)
                        for j,r in enumerate(batches):
                            k=r[1];v=k[:,6]-18
                            tail=b.pad(t,r[0])[:,18:38,None].expand(-1,-1,9,-1).clone()
                            base=tail[ii,v].float()
                            tail[ii,v]=(base+delta[8*j:8*j+8]).bfloat16()
                            doses.append((tail[ii,v].float()-base).norm(dim=-1).cpu())
                            r[2]=[h.contiguous()for h in tail.transpose(1,2).split(3,1)]
                        del delta
                    del allv,raw,src,parts
                log('B'+str(l),l+2,42)
        h=t.cat([t.cat([v[ii,:,r[1][:,7]-18]for v in r[2]],1)for r in batches])
        score=b.p56.score56(t,net,h,log)
        np.savez(d/'field.npz',score=score,rec=records,units=picked,stats=stats,dose=t.cat(doses).numpy())
        need(np.isfinite(score).all() and np.array_equal(score[:,0],np.load(ROOT70/'cross1/local/field.npz')['score'][:,0]),'replay')
        log('saved',42,42)
if __name__=='__main__':
    p=plan74(sys.argv[-1])
    b.gpu.__globals__['D']=OUT
    b.gpu(p,run74)
