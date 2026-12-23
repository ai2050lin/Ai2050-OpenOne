"""New prefixes, old positives. Native interventions and two independently dose-matched tests."""
from p4559_middle import intervention
from p4556_internal import maskset
from p4559_base import *
ARMS='F E clampA clampM eqA eqM contextM shiftedM matchM aliasM shamM'.split()
def add_path(t,net,layer,x,m,rot,dx,att):
    q,k,v=net.qkv(layer,x,rot)
    p=x+project(masked_output(t,layer,q,k,v,m),layer)
    def adjust(z):
        z[:,18:34]=(z[:,18:34].float()+dx).bfloat16()
    if att:adjust(p)
    y=p+layer.mlp(layer.post_attention_layernorm(p))
    if not att:adjust(y)
    return y
def run(p,d):
    bank=read(D/'roster/local/bank.json')
    rows=bank['rows'];n=len(rows);ext=rows+[rows[-1]]*((-n)%8)
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=packed(t,net,old,rows);blocks=[]
        length=t.tensor([r['pos'][6]-18 for r in ext],device='cuda')
        loc=t.arange(16,device='cuda')[None,:]
        align=[]
        for key in ['alias','sham']:
            ix=t.tensor([r[key]for r in ext],device='cuda')[:,None]
            j=(((loc+.5)*length[ix]/length[:,None]).long()).minimum(length[ix]-1)
            align.append((ix,j))
        for x,k,_ in batches:
            side=positions(t,k,64)[0][:,:,None]
            blocks.append([[x],k,side,maskset(t,k,m)[1]])
        del batches
        def dump(l):
            path=d/('names'+str(l)+'.npy')
            values=t.cat([t.stack([(u.float()*r[2][:,:u.shape[1]]).sum(1)for u in r[0][:2]],1)for r in blocks])
            np.save(path,values[:n].cpu().numpy())
        dump(0)
        nrow=len(ext);log('prepared',1,41)
        delta=t.empty((nrow,16,5120),device='cuda')
        other=t.empty_like(delta);rec=t.zeros((12,nrow,9),device='cuda')
        err=t.zeros((12,len(blocks)),device='cuda')
        for l in range(40):
            with net.block(l)as layer:
                for j,r in enumerate(blocks):
                    states,k,name,cut=r;w=states[0].shape[1]
                    if l==0:states.append(states[0])
                    if l<8 or l>=20:
                        r[0]=[old.apply(layer,pad(t,x),cut if l<8 and a==1 else m,rot)[:,:w].contiguous() for a,x in enumerate(states)]
                        continue
                    if l==8:states.extend([states[1]]*(len(ARMS)-2))
                    def step(i,force=None):
                        return intervention(t,net,layer,pad(t,states[i]),m,rot,name,force)
                    f,df=step(0);e,de=step(1)
                    if j==0:require(t.equal(f,old.apply(layer,pad(t,states[0]),m,rot)),'F')
                    ix=slice(8*j,8*j+8)
                    for out,h,b in zip((other,delta),df,de):
                        out[ix]=(h[:,18:34]-b[:,18:34])*name[:,18:34]
                    a=step(2,(df[0],None))[0];b=step(3,(None,df[1]))[0]
                    states[:4]=[x[:,:w].contiguous()for x in (f,e,a,b)]
                if 8<=l<20:
                    for j,r in enumerate(blocks):
                        ix=slice(8*j,8*j+8);states=r[0];w=states[0].shape[1]
                        at=other[ix];ml=delta[ix];ct=ml[ii^1]
                        same,wrong=[delta[a[ix],b[ix]]for a,b in align]
                        def balance(z):
                            amp=z.norm(dim=-1,keepdim=True)
                            goal=amp.amin(0,keepdim=True)
                            return z*(goal/amp.clamp_min(1.e-14))
                        q=balance(t.stack([at,ml,ct]));h=balance(t.stack([ml,same,wrong]))
                        vec=[*q.unbind(0),t.roll(q[1],347,-1),*h.unbind(0)]
                        def nrm(x):return x.square().sum((1,2))
                        rec[l-8,ix]=t.stack([nrm(z)for z in [at,ml,*vec]],-1)
                        def spread(y):
                            a=y.norm(dim=-1);return (a-a[:1]).abs().max()/(1+a.max())
                        err[l-8,j]=t.maximum(spread(q),spread(h))
                        for a,v in enumerate(vec,4):
                            z=add_path(t,net,layer,pad(t,states[a]),m,rot,v,a==4)
                            states[a]=z[:,:w].contiguous()
                if l+1 in [8,12,16,20]:dump(l+1)
                log('B'+str(l),l+1,41)
        E=t.cat([t.stack([x[ii,r[1][:,-1]]for x in r[0]],1)for r in blocks])
        scores=p56.score56(t,net,E,log)[:n]
        log('saving',41,41)
        out=dict(score=scores,dose=rec[:,:n].cpu().numpy(),err=err.cpu().numpy())
        np.savez(d/'field.npz',**out)
        require(all(np.isfinite(v).all()for v in out.values())and out['err'].max()<1.e-5,'finite or dose')
        require(np.array_equal(scores[length[:n].cpu().numpy()==1],np.repeat(scores[length[:n].cpu().numpy()==1,:1],len(ARMS),1)),'one token')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,budgetMiB=768,arms=ARMS,
        scope='359 success-enriched species, two new 18-token frames, no gold cue. Two names for all, historical name additionally for prior 63. Selected on past success, not an unbiased or held plant set. Whole genus and family dependence. New frame diagnostic on known plants. GPU under 1h.',
        method='F natural, E name-internal link cut B0..7. B8..19 on name tokens: clampA/M replace residual increments by F. eqA/eqM add F minus E attention or MLP increments to current recipient after corresponding update, matched to token-wise minimum with same-name opposite-frame M, plus coordinate roll 347. Independent matchM/aliasM/shamM normalize self M, other-name M of same species and same-hue congener to token-wise minimum. Fractional midpoint aligned. Uses teacher states and external labels only to construct controls. Never claim prediction, independent addressing or weight edits. Additive doses before rounding, after attention before MLP, after MLP for M. Save FP32 sums from BF16 name states.',
        criteria='Old 334 (without historic) primary, 63 (incl history) descriptive. All 4/6 and full vocab top1 separately. G centered 11-way to F relative E. Require positive bounded G and paired advantage versus shifted, A, opposite-prefix for context, versus wrong species for alias, scientific and common, plus same-color within-genus differential recovery and equal-length sensitivity. Inspect genotype pairing across prefix, same-gold contrast and behavior, all four rare different-color pairs. No identification on errors. Require one-token null and exact native computation.')
    gpu(protocol('retest',spec,['middle','retest'],['roster','effects','valuecheck']),run)
