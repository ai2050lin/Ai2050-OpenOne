"""Recover input right vectors and frozen projected V tables without model forwards."""
from p4548_base import *
def solve(d,store):
    begin=time.monotonic()
    def log(i,what):
        e=time.monotonic()-begin
        message=f'{now()} {what} {i}/7 elapsed_s={e:.2f} ETA_s={e*(7-i)/max(i,1):.2f}'
        print(message,flush=True)
        if store:
            with (d/'progress.log').open('a',encoding='utf8') as w:print(message,file=w,flush=True)
    log(0,'start')
    from safetensors import safe_open
    import torch
    X,raw,ix,_,_,ids,end,diff,same,tok=layout42()
    devs,f,g=split()
    require(not set(f)&set(X['meta']['family'][ix]),'overlap')
    _,delta,_,tt=descriptors(devs.ravel());rr,cc=np.where(delta&(np.arange(len(tt))[:,None]%2==0))
    _,ng,n=np.unique(g,return_inverse=True,return_counts=True)
    weight=1/(n[ng[rr//2]]*delta[rr].sum(1))
    keys=np.unique(tok[diff|same]);own=np.unique(tok[:2996][diff[:2996]])
    total=np.union1d(keys,tt[delta])
    old=np.load(SRC43/'formula/local/map.npz')
    require(np.array_equal(own,old['keys']),'P4543 changed-token identity')
    snap=read(SRC43/'replay/offline_plan.json')['snapshot']
    wm=read(MODEL/'model.safetensors.index.json')['weight_map']
    shard=wm['model.embed_tokens.weight']
    require(sha(MODEL/shard)==snap['hashes'][shard],'weights')
    with safe_open(MODEL/shard,framework='pt',device='cpu') as sf:
        E=sf.get_tensor('model.embed_tokens.weight')[torch.tensor(total.astype(np.int64))].double().numpy()
        def get(k):return sf.get_tensor('model.layers.0.'+k+'.weight').double().numpy()
        V=get('self_attn.v_proj')*get('input_layernorm')[None,:];O=get('self_attn.o_proj')
    eps=read(MODEL/'config.json')['rms_norm_eps']
    E/=np.sqrt(np.mean(E*E,1,keepdims=True)+eps)
    fit=np.load(SRC43/'rank/local/fixed.npz')
    L=(O.reshape(5120,8,5,128)*fit['alpha'].reshape(1,8,5,1)).sum(2).reshape(5120,1024)
    require(np.array_equal(L.astype('f'),old['left']) and np.allclose(O@fit['beta'],old['bias'],rtol=0,atol=1e-10),'L offset')
    log(1,'weights')
    ql,tl=np.linalg.qr(L);qr,tr=np.linalg.qr(V.T)
    u,s,vt=np.linalg.svd(tl@tr.T,full_matrices=False)
    B=qr@vt.T
    P=tr.T@vt.T # V B, so M=QL U S B^T
    a=E[np.searchsorted(total,keys)]
    exact=a@V.T
    gap=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b))
    coef=a@B
    audit=dict(rank=int(np.sum(s>s[0]*1.e-10)),relativeS=gap(s,old['singular']),orth=float(np.abs(B.T@B-np.eye(1024)).max()),
        relativeV=gap(coef@P.T,exact),relativeM=gap(((coef*s)@u.T)@ql.T,exact@L.T),
        dims=[int(np.searchsorted(np.cumsum(s*s)/sq(s),z)+1)for z in (.5,.9,.99)],changedIDs=len(own),keys=len(keys),
        devPairs=len(devs),devFamilies=len(set(f)),devPositions=len(rr),subjects=len(set(X['meta']['subject'][ix[:2996]])))
    require(audit['dims']==[210,484,639] and audit['rank']==1024 and max(audit[v]for v in ['relativeS','orth','relativeV','relativeM'])<1e-10,'core')
    log(2,'SVD')
    coords=[coef[:,:k]for k in [210,484,639,1024]]
    maps=[c@P[:,:c.shape[1]].T for c in coords]
    rng=np.random.default_rng(4548)
    for b in [np.linalg.qr(rng.standard_normal((5120,484)))[0],B@np.linalg.qr(rng.standard_normal((1024,484)))[0],qr@np.linalg.svd(tr,full_matrices=False)[0][:,:484]]:
        coords.append(a@b);maps.append(coords[-1]@(V@b).T)
    log(3,'controls')
    # Reduced rank regression on train-only differences, in orthogonal output coordinates.
    de=E[np.searchsorted(total,tt[rr^1,cc])]-E[np.searchsorted(total,tt[rr,cc])]
    H=((de@B)*s)*np.sqrt(weight[:,None])
    vals,U=np.linalg.eigh(H.T@H)
    U=U[:,-484:]
    maps.append(((((coef*s)@U)@U.T)/s)@P.T)
    log(4,'train')
    r,c=np.where(diff|same)
    i=np.searchsorted(keys,tok[r,c]);j=np.searchsorted(keys,tok[r^1,c])
    dx=sq(a[j]-a[i]);dy=sq((exact[j]-exact[i])@tl.T)
    out=[]
    for k,y in enumerate(maps):
        p=sq(coords[k][j]-coords[k][i]) if k<len(coords)else np.zeros_like(dx)
        pred=((y[j]-y[i])-(exact[j]-exact[i]))@tl.T
        out.append(np.stack([dx,p,dy,sq(pred)],-1))
    stats=np.stack(out,1)
    require(np.all(stats[~diff[r,c]]==0),'identical')
    audit['trainingTrace484']=float(vals[-484:].sum()/vals.sum())
    audit['isotropic']=[float(sq(s[:k])/sq(s)) for k in (210,484,639,1024)]
    print(audit,flush=True)
    log(5,'geometry')
    products=dict(table=np.stack(maps,1).astype('f'),keys=keys,stats=stats,rows=r,positions=c,B=B.astype('f'),VB=P.astype('f'),S=s,dev_out=U.astype('f'))
    log(6,'checks')
    if store:
        save(d/'summary.json',audit)
        np.savez(d/'basis.npz',**products)
    else:
        z=np.load(d/'basis.npz')
        for key in products:require(np.allclose(z[key],products[key],atol=1.e-8,rtol=1.e-7),key)
    log(7,'done')
if __name__=='__main__':
    calc(protocol('basis',SPEC48,['basis']),solve)
