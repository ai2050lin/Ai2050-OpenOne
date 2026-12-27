"""Exploratory upper bounds from observed grid. Not a deployable predictor."""
from p4679_metrics import *
for tag in models:
    d=B/tag[0]
    a=np.load(d/'arms.npz')
    z=np.load(d/'scores.npy')[:n]
    p=np.load(d/'forecast20.npz')['joint']
    actual=np.load(d/'target.npy')[:,0]
    grid=np.stack([a['d'+str(i)] for i in range(-4,5)],1)
    wins=grid.argmax(-1)
    step=np.arange(1,5)
    intended=4+(1-2*inn[:,None])*step
    proposed=4+np.where(p[:,0:1]>0,1,-1)*step
    hit=wins==other[:,None]
    best=hit.any(1)
    directed=hit[ix[:,None],intended].any(1)
    est=hit[ix[:,None],proposed].any(1)
    endpoint=grid[ix,4+(1-2*inn)*4]
    # Post hoc comparison of two-colour separation to the eleven-way task.
    pair=(grid[ix,:,other]>grid[ix,:,truth]).any(1)
    pick=np.load(d/'site.npz')['Ldose']
    md=np.load(d/'site.npz')
    results={}
    for kind,mask in [('real',groups<24),('material',groups>=24)]:
        for fam,lim in [('all',ix>=0),('verb',ix%8<4),('ordinal',ix%8>=4)]:
            m=mask&lim
            e=m&diff&(z.argmax(1)==truth)
            # Subtract frame + language fixed effects for diagnostic only.
            def center(x):
                a=x.copy()
                for j in range(3):
                    v=a[language==j].reshape(-1,8)
                    a[language==j]=(v-v.mean(0)).flatten()
                return a
            v=center(actual)
            err=center(p[:,0])-v
            direction=ix//2%2
            masses={}
            for u,r in [('E',range(14,20)),('L',range(24,28))]:
                prob=np.stack([md['slots'+str(k)] for k in r]).mean((0,2))
                masses[u]=stat(prob[ix,direction]-prob[ix,1-direction],m)
            results[kind+'_'+fam]=dict(count=int(e.sum()),at2=int((e&(endpoint.argmax(1)==other)).sum()),
                either=int((e&best).sum()),directed=int((e&directed).sum()),predictedDirection=int((e&est).sum()),
                onlyTwoColor=int((e&pair&~best).sum()),neverEvenTwo=int((e&~pair).sum()),
                meanAbsLoss=stat(abs(pick),m&diff),
                coefCentered=stat(v*v-err*err,m,v*v),attention_advantage=masses)
    print(tag,results['real_all'],results['material_all'])
    write(B/f'{tag}_limits.json',results)
