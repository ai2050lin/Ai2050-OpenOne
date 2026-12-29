"""P4745. Frozen tests on object groups plus descriptive stage and safety readouts."""
from p4745_predict import *
from tools.power_analysis import check_phase
import json
N=491*8
def mse(v):return dot(center(v),center(v))/5
def ci(v):
    g=v[:N].reshape(491,8,-1).mean(1)
    rng=np.random.default_rng(4745)
    reps=sum(g[rng.integers(a,b,(10000,b-a))].sum(1)for a,b in [(0,96),(96,320),(320,416),(416,491)])/491
    return np.quantile(reps,[.025/12,1-.025/12],axis=0)
def advantage(z,p=4,a=None):
    if a is None:a=z[1]-z[0]
    return cos(a,z[p]-z[0])-cos(a,z[p+1]-z[0])
def as_mask(rows,doc,s):
    i=np.arange(len(rows));lab=np.array([r['gold']for r in rows]);gold=np.array(doc['cols'])[:,0][lab]
    def tok(r):return {r['ids'][p]for p in r['N']}
    clean=np.array([all(not tok(r)&tok(rows[j^u])for u in (1,3,5,7))for j,r in enumerate(rows)])
    sizes=np.array([len(r['N'])for r in rows])
    fam=np.array([r['family']for r in rows])
    match=(fam==fam[i^4])&(abs(sizes[i^1]-sizes[i^5])<=1)&clean
    good=s['logits'][1].argmax(1)==lab
    full=s['tokens'][1,:,0]==gold
    def block(x,n=8):return x.reshape(-1,n).all(1).repeat(n)
    m=i<N;t=~m
    masks=dict(main=m,daily=i<768,oldPlant=(i>=768)&(i<2560),recent=(i>=2560)&(i<3328),fresh=(i>=3328)&m,
               clean=block(clean)&m,matched=match&m,known=block(good)&m,hard=block(clean&good)&m,full=block(full)&m,
               frame0=(i//8%2==0)&m,frame1=(i//8%2==1)&m,stress=t,stressKnown=t&block(good),stressBoth=t&block(good,2),
               stressHard=t&block(good&clean),stressFull=t&block(full))
    return masks,good,full,lab,gold
def angular(v):
    x=v.reshape(-1,8,v.shape[-1]).astype(float)
    G=x@x.transpose(0,2,1)
    idx=np.arange(8)
    def inner(a,b,c,d):
        return G[:,a,c]-G[:,a,d]-G[:,b,c]+G[:,b,d]
    def unit(c,d):
        denom=np.sqrt(np.maximum(0,inner(idx,idx^2,idx,idx^2)*inner(c,d,c,d)))
        return inner(idx,idx^2,c,d)/np.maximum(denom,1e-12)
    return np.stack([(unit(idx^1,idx^j)-unit(idx^5,idx^j)).ravel()for j in [3,7]],1)
def trajectory(d,e):
    z={}
    for k in [0,8,14]:
        for a,v in zip(('name','role','last'),e['h'+str(k)]):
            z[f'{a}{k}']=angular(v)
    h=np.load(d/'track.npz')['late']
    for k,v in enumerate(h[1:],15):
        z[f'last{k}']=angular(v)
        z[f'write{k}']=angular(v-h[0])
    return z
def diagnose(z,u,v):
    up=(u<=0)&(v>0);down=(u>0)&(v<=0)
    return dict(mean=z.mean(),sd=z.std(),pos=int((z>0).sum()),upRetain=int((up&(z>0)).sum()),downRetain=int((down&(z<=0)).sum()),
                rmsFromFinal=np.sqrt(np.mean((z-v)**2)),naturalFlip=int(((u<=0)&(z>0)).sum()))
def causal(y,good,lab,m):
    def hit(j):return y[j]==lab
    cor=m&good;hurt=cor&~hit(10)
    def counts(a,b):
        return dict(recovered=int((hurt&hit(a)).sum()),control=int((hurt&hit(b)).sum()),onlyTrue=int((hurt&hit(a)&~hit(b)).sum()),
                    onlyFalse=int((hurt&~hit(a)&hit(b)).sum()),added=int((cor&hit(10)&~hit(a)).sum()),
                    addedControl=int((cor&hit(10)&~hit(b)).sum()))
    return dict(n=int(m.sum()),correct=int(cor.sum()),omitDamage=int((cor&~hit(0)).sum()),damage=int(hurt.sum()),
                restored=int((hurt&hit(13)).sum()),ind=counts(11,12),matched=counts(14,15))
def score(tag):
    d=R/tag;doc=read(R/f'{tag}.json');rows=doc['rows'];n=len(rows)
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    assert read(d/'early.json')['sha']==sha(d/'early.npz')
    e=np.load(d/'early.npz');s=np.load(d/'scores.npz');b=np.load(d/'branches.npz')
    z=center(s['logits'].astype(float));tr=center(b['traj'].astype(float));cl=center(b['clamp'].astype(float))
    assert z.shape==(17,n,11)and np.isfinite(s['kl']).all()
    a=z[1]-z[0];masks,good,full,lab,gold=as_mask(rows,doc,s)
    path=trajectory(d,e);u0,u=list(path.values())[-1].T
    v0=advantage(z,2);v=advantage(z);w=advantage(z,6)
    alt={k:advantage(h,4,a)for k,h in zip(['stopAtt','stopMLP','stopBoth'],cl)}
    branches={k:advantage(h,4)for k,h in zip(['ownAtt','ownMLP','ownBoth'],cl)}
    # Fixed original target vs moving target, raw head projection vs normalized layer lens.
    traj={f'{label}{t}':advantage(k[j],4,ref) for t,k in enumerate(tr)
          for label,j,ref in [('lin',1,None),('lens',0,None),('fixed',0,a)]}
    traj.update(alt);traj.update(branches)
    Y=np.stack([u0,u,v0,v0-u0],1)
    p={k:(e[k]-Y)**2 for k in ['lex','hs0','hs8','hs14']}
    E=mse(z-z[1]);delta=p['lex']-p['hs14']
    tests=dict(input=u,output=v,angle=w,error=E[7]-E[6],mlp=(alt['stopMLP']-v)**2-(alt['stopAtt']-v)**2,
               predictInput=delta[:,1],predictTurn=delta[:,3])
    vals=np.stack(list(tests.values()),1);lo,hi=ci(vals)
    stats={k:dict(mean=x[:N].mean(),lo=l,hi=h,wins=int((x[:N].reshape(-1,8).mean(1)>0).sum())) for (k,x),l,h in zip(tests.items(),lo,hi)}
    passed=[bool(all(stats[j]['lo']>0 for j in key)) for key in [('input','output'),('angle','error'),('mlp',),('predictInput','predictTurn')]]
    def subset(m):
        if not m.any():return None
        def pair(j):return (E[j+1,m]-E[j,m]).mean()/E[0,m].mean()
        return dict(n=int(m.sum()),entry=[u0[m].mean(),u[m].mean()],output=[v0[m].mean(),v[m].mean(),w[m].mean()],
                    advantage=[pair(k)for k in [2,4,6]],gap=E[0,m].mean(),err=E[:,m].mean(1).tolist(),
                    early={k:z1[m].mean(0).tolist() for k,z1 in p.items()},
                    stages={k:vv[m].mean(0).tolist()for k,vv in path.items()},
                    neg=int((u[m]<=0).sum()),up=int(((u[m]<=0)&(v[m]>0)).sum()),down=int(((u[m]>0)&(v[m]<=0)).sum()),
                    branches={k:diagnose(q[m],u[m],v[m])for k,q in traj.items()},
                    behavior=causal(z.argmax(-1),good,lab,m),tokens=causal(s['tokens'][:,:,0],full,gold,m))
    out=dict(tests=stats,passed=passed,power=check_phase(.2,491,1,.05/12),maskCounts=e['masks'].sum(1).tolist(),
             qual={k:subset(m)for k,m in masks.items()})
    write(R/f'{tag}_metrics.json',out)
    np.savez(d/'trace.npz',**path,**traj,entry=u,output=v,matched=w,truth=Y,tests=vals,E=E,
             **{'mask_'+k:m for k,m in masks.items()})
    print(tag,passed,stats,flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:score(tag)
