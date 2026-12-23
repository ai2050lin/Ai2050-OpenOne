"""One-sided cross-name lookup, held-out clean galleries. Each species is a clustered unit."""
from p4561_effects import *
def norm(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1.e-12)
def run(d,store):
    a,k,u,v,new,_=who();pool=nowcase()[2]['pool'];fold=k['fold'];ext=p60.field('expand')
    arms=armnames('heads');N=len(arms);strict=k['strict']
    require((strict<=pool).all()and (strict&new).sum()==31,'scope')
    hits=np.zeros((4,2,N,len(a),10,4))
    stats=[];members=[];pick=[];ref=p60.field('fixed')['hit']
    for place,l in enumerate([8,12,16,20]):
        z=np.load(D/'heads/local'/('pool'+str(l)+'.npy'),mmap_mode='r').reshape(334,4,N,5120)
        natural=norm(gallery(l).astype(float).reshape(334,4,5120))
        for n,(g1,g2)in enumerate(ext['groups']):
            m=(fold==g1)|(fold==g2);test=np.flatnonzero(m);tr=natural[~m].mean(0)
            subset=np.flatnonzero(m&pool);cross=np.searchsorted(test,subset)
            require(np.array_equal(m,ext['avail'][:,n]),'gallery folds')
            for j in range(4):
                Q=norm(z[subset,j].astype(float));G=natural[test,j^3]
                for b,(src,dest)in enumerate([(norm(Q-tr[j]),norm(G-tr[j^3])),(Q,G)]):
                    score=(src.reshape(-1,5120)@dest.T).reshape(len(subset),N,-1)
                    gap=score-score[np.arange(len(subset)),:,cross][:,:,None]
                    hit=(gap.max(-1)<1.e-7)/(abs(gap)<1.e-7).sum(2)
                    hits[place,b,:,:,n,j][:,subset]=hit.T
        for b,method in enumerate(['fixed','raw']):
            require(np.array_equal(hits[place,b,0,pool],ref[place,2*b,0,pool]),'reference')
            for label,mask in [('strict',strict),('unranked',strict&new),('all',pool)]:
                for meta,i,agg in records(a,mask):
                    x=hits[place,b].sum((2,3))[:,i]/16
                    info=dict(**meta,sample=label,layer=l,method=method)
                    for j,key in enumerate(arms):
                        stats.append(add(dict(**info,arm=key),agg,dict(hit=x[j],loss=x[0]-x[j]),{}))
                    for c,off,key,cut,save in plans():
                        ci=arms.index(cut);si=arms.index(save)
                        pick.append(add(dict(**info,block=c,unit=key),agg,dict(damage=x[0]-x[ci],rescue=x[si]-x[off],
                            overCut=x[arms.index('cut'+c+'_ctrl')]-x[ci],overSave=x[si]-x[arms.index('save'+c+'_ctrl')]),{}))
        print(now(),l,'retrieval',flush=True)
    for i in np.flatnonzero(strict):
        for b,method in enumerate(['fixed','raw']):
            for j,key in enumerate(arms):
                y=hits[:,b,j,i]
                members.append(dict(code=a[i]['code'],method=method,arm=key,total=y.sum(),taxon=y[...,:2].sum(),alias=y[...,2:].sum(),
                    flower=y[...,::2].sum(),leaf=y[...,1::2].sum(),hs8=y[0].sum(),hs12=y[1].sum(),hs16=y[2].sum(),hs20=y[3].sum()))
    pack(d,'field.npz',dict(hit=hits),store)
    report(d,store,dict(members=members,paths=pick,stats=stats))
if __name__=='__main__':
    calc(protocol('identity',dict(SPEC,method='Exact P4560 fixed one-sided estimator. Cross both alias and focus, natural F gallery, training-only F centering. Fixed top1 ties at 1e-7. Raw cosine sensitivity. 16 correlated trials per species per depth. Primary strict 42 at BOTH hs16/20 as per heads, plus unranked and broad. Damage and rescue vs block, separate same-count placebo contrasts. No retuning or new holdout.'),['identity','heads','effects'],['heads']),run)
