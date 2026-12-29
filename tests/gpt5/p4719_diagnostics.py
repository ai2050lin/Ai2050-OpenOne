"""Secondary, descriptive controls. No adjustment of the registered prediction model."""
from p4719_score import *
def diagnostics(tag):
    f=verify(tag);a=dict(np.load(f/'test.npz'))
    pairs=read(R/'pairs.json');out=dict(swap={},alias={})
    g=response(a['grid'])-response(a['common'])[None,None,:,:,:,None]
    for j,k in enumerate(['K','V','Q']):
        out['swap'][k]=[]
        for i,key in enumerate(['K','V','Q','reverse']):
            if i==j:continue
            u=a['amp'][j]
            h=a['amp'][i]if i<3 else u[::-1]
            ip=cos(u.T,h.T)
            cells=[]
            for r in range(3):
                x,y=g[j,j,r],g[j,i,r]
                den=sq(x-y)
                turn=1-sq(norm(x)-norm(y))/den
                # independent decomposition via the inner product
                assert np.allclose(avg(2*norm(x)*norm(y)*(1-cos(x,y)))*N*8,turn*den)
                flat=cos(x,y)
                cells.append(dict(turn=ci(turn),rotate=ci(avg(flat)),signFlip=ci(avg(flat<0)),
                    gain=ci(np.sqrt(sq(y)/sq(x))),residual=ci(1-(sq(x)+sq(y)-den)**2/(4*sq(x)*sq(y)))))
            out['swap'][k].append(dict(curve=key,inputCos=ip.tolist(),cells=cells))
    z=response(a['plant'])-response(a['common'][0])[:,:,None,None]
    # no cancellation of common receiver or donor prior in the primary score.
    def compare(x):
        u,v=x[:,:,0],x[:,:,1]
        q=cos(u,v)-cos(u,v[:,:,np.arange(u.shape[2])^1])
        delta=q.mean((0,1)).reshape(-1,2).mean(1)
        fam=np.array([p[0]['family']for p in pairs])
        byFam={k:float(delta[fam==k].mean())for k in sorted(set(fam))}
        equal=np.array(list(byFam.values()))
        rng=np.random.default_rng(4719)
        perm=(rng.choice([-1,1],(50000,len(equal)))@equal)/len(equal)
        return dict(adv=float(delta.mean()),family=byFam,equalFamily=float(equal.mean()),positive=int((delta>0).sum()),randomization=float((1+(perm>=equal.mean()).sum())/50001))
    out['alias']['all']=compare(z)
    out['alias']['noDonorMean']=compare(z-z.mean(0,keepdims=True))
    raw=a['donorV'].astype(float).transpose(1,0,2).reshape(2,len(pairs)*2,-1);raw-=raw.mean(1,keepdims=True)
    out['alias']['upstream']=compare(raw[None,None])
    print(tag,'V Q and reverse',[(r['curve'],round(np.mean(r['inputCos']),4),round(r['cells'][0]['turn'][0],4))for r in out['swap']['V']])
    print('adv, equal family, pairs positive, permutation',[(v['adv'],v['equalFamily'],v['positive'],v['randomization'])for v in out['alias'].values()])
    write(R/f'{tag}_diagnostics.json',out)
if __name__=='__main__':
    check_write(R,1<<26)
    for tag in sys.argv[1:] or MODELS:diagnostics(tag)
