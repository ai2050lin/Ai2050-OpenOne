"""Conditional rank check. Other 2-D planes in the exact same two heads."""
from p4518_route_fixed import *
K18=BASE18/'controls'
def controls18(q,log):
    from safetensors import safe_open
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    pairs,meta=pairs18(q,m,z,f,b,te);i,j=pairs.T
    R=np.load(R18/'local'/'panel.npz')
    N=np.load(I18/'local'/'panel.npz')
    folder=grid.parent.MDL;ix=read(folder/'model.safetensors.index.json')['weight_map']
    O='model.layers.29.self_attn.o_proj.weight'
    U='model.layers.34.mlp.up_proj.weight';G='model.layers.34.post_attention_layernorm.weight'
    for name in set(ix[v] for v in [O,U,G]):need(file_sha(folder/name)==q['snapshot']['hashes'][name],'snapshot')
    rng=np.random.default_rng(4518)
    ids=rng.choice(np.setdiff1d(np.arange(17408),TST[:2]),size=(1024,2),replace=False)
    with safe_open(str(folder/ix[O]),framework='pt',device='cpu')as src0:
        mat=src0.get_tensor(O)[:,np.r_[1792:1920,1280:1408].tolist()].float().numpy()
    with safe_open(str(folder/ix[U]),framework='pt',device='cpu')as src0:
        scale=src0.get_tensor(G).float().numpy()
        up=src0.get_tensor(U)[TST[:2]+ids.ravel().tolist()].float().numpy()
    P=((up.astype(float)*scale)@mat).reshape(-1,2,256).transpose(0,2,1)
    need(abs(P[0]-R['effective']).max()<1e-9,'row replay')
    Q=np.linalg.qr(np.concatenate([P,rng.standard_normal((1024,256,2))]))[0]
    need(abs(Q.transpose(0,2,1)@Q-np.eye(2)).max()<1e-9,'orthonormal')
    a=act18(29)[0][h][:,:,:,[14,10],:].reshape(*h.shape,256).astype(float)
    v=a[i]-a[j]
    mask0=np.array([r['evaluate']for r in meta])
    clean=mask0 & N['noOverlap'] & np.array([r['tail']for r in meta])
    with_tie=clean&(R['chars']==.5)
    log('planes',1,4)
    dot=[];energy=[]
    for n in range(0,len(Q),64):
        y=(v.reshape(-1,256)@Q[n:n+64].transpose(1,0,2).reshape(256,-1)).reshape(len(i),2,2,-1,2)
        dot.append(.5+.5*np.sign((y[:,0]*y[:,1,::-1]).sum(-1)).mean(1))
        energy.append(np.square(y).sum((1,2,4)))
    dot=np.concatenate(dot,1);energy=np.concatenate(energy,1)
    need(np.array_equal(dot[:,0],R['plane']),'direct')
    summary=[];rows=[]
    for n,(group,mask) in enumerate([('all',mask0),('clean',clean),('charsTie',with_tie)]):
        gg=defaultdict(list)
        for u in np.flatnonzero(mask):gg[meta[u]['family'],meta[u]['genus']].append(u)
        fam=[k[0]for k in gg]
        base=np.stack([dot[kk].mean(0)for kk in gg.values()])
        score=base.mean(0)
        frac=np.mean([energy[kk].sum(0)/(v[kk]**2).sum()for kk in gg.values()],0)
        draws=draw14(fam)
        for tag,sl in [('native',slice(1,1025)),('gaussian',slice(1025,None))]:
            c=score[sl];w=frac[sl]
            diff=base[:,0]-base[:,sl].mean(1)
            gap=ci17(draws@diff/draws.sum(1))
            summary.append(dict(scope=group,control=tag,n=int(mask.sum()),genera=len(gg),families=len(set(fam)),original=score[0],
                median=float(np.median(c)),q025=float(np.quantile(c,.025)),q975=float(np.quantile(c,.975)),atOrBelow=int((c<=score[0]+1e-10).sum()),
                gap=gap[0],lo=gap[1],hi=gap[2],energy=frac[0],controlEnergy=float(np.median(w)),energyAtLeast=int((w>=frac[0]).sum())))
        for r,s0 in enumerate(score):
            rows.append(dict(scope=group,plane=r,kind='focus' if r==0 else 'native' if r<=1024 else 'gaussian',
                row1=9998 if r==0 else int(ids[r-1,0])if r<=1024 else '',row2=7339 if r==0 else int(ids[r-1,1])if r<=1024 else '',score=s0,energy=frac[r]))
        log(group,n+2,4)
    return dict(clean=[v for v in summary if v['scope']=='clean'],limit='Descriptive reference set, not a randomization p-value. Does not condition on activation energy or address selection. Matched dimension and same heads only.'),rows,summary
if __name__=='__main__':
    stage18(K18,controls18,dict(common=SPEC18,posthoc='Observed poor orientation in the 2D plane. Seed 4518, 1024 other pairs without replacement of actual B34 up rows excluding both focus rows and 1024 isotropic Gaussian planes, all orthonormalized in the same 256 components. Compare paired orientation, cluster CI for difference vs control mean, and fraction of within-genus contrast energy captured (equal genus ratio of sums). Not causal or independent.'),[S18,I18,R18],['p4518_neighbors.py','p4518_identity.py','p4518_sources.py','p4518_route_fixed.py'])
