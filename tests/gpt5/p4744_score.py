"""P4744. Confirmatory contrasts and exploratory mechanism audits, local only."""
from p4744_predict import *
from tools.power_analysis import check_phase
import json
def mse(x):return dot(center(x),center(x))/5
def loadmat(d):
    return dict(zip(read(d/'arms.json'),center(np.load(d/'scores.npz')['logits'].astype(float))))
def resample(x):
    v=x.reshape(416,8,-1).mean(1)
    rng=np.random.default_rng(4744)
    z=sum(v[rng.integers(a,b,(10000,b-a))].sum(1)for a,b in [(0,96),(96,320),(320,416)])/416
    return np.quantile(z,[.025/12,1-.025/12],axis=0)
def qualify(doc,L,s):
    rows=doc['rows'];gold=np.array([r['gold']for r in rows])
    good=L['free_own'].argmax(1)==gold
    hit=s['tokens'][1,:,0]==np.array(doc['cols'])[:,0][gold]
    def tok(x):return set(x['ids'][j]for j in x['N'])
    clean=np.array([all(not tok(x)&tok(rows[i^k]) for k in [1,3,5,7])for i,x in enumerate(rows)])
    def block(x):return x.reshape(-1,8).all(1).repeat(8)
    gs=read(R/'groups.json')
    earlier=np.repeat([all(x['prior']==3 for x in g)for g in gs],8)
    i=np.arange(len(good));fam=np.array([x['family'] for x in rows])
    m=dict(all=i>=0,daily=i<768,plant=(i>=768)&(i<2560),fresh=i>=2560,
           clean=block(clean),known=block(good),full=block(hit),prior=earlier,hard=block(clean&good),
           sameFamily=(fam==fam[i^4])&(fam==fam[i^2]),frame0=i//8%2==0,frame1=i//8%2==1)
    return m,good,hit
def summary(tag):
    d=R/tag
    for key,val in read(d/'done.json').items():assert sha(d/key)==val,key
    assert sha(d/'early.npz')==read(d/'early.json')['sha']
    doc=read(R/f'{tag}.json');L=loadmat(d);s=np.load(d/'scores.npz');e=np.load(d/'early.npz')
    y=targets(L);old=targets(loadmat(old43/tag));m,good,hit=qualify(doc,L,s)
    x=y[:,1,0];n=len(x);assert n==3328 and len(L)==24
    base=np.array([old[u,1,0].mean() for u in e['mask']])[np.arange(n)//8%4]
    shared=y[:,[0,2,3,4],0].mean(1)
    control=(base-x)**2
    err={k:mse(v-L['free_own'])for k,v in L.items()}
    om=err['free_omit'];natural=L['free_own'].argmax(1)
    def adv(k):return err[k+'_third']-err[k+'_alias']
    def decline(k):return adv(k+'free')-adv(k+'g')
    t=np.load(d/'match.npz')
    z=center(t['logits'].astype(float));energy=dot(z[:,:,1:]-z[:,:,:1],z[:,:,1:]-z[:,:,:1])
    goal=.25*energy[0].min((0,1))
    dev=abs(energy/goal-1).max((1,2));strict=dev[-1]<=.02
    m['strict']=strict
    h=center(t['split'].astype(float))
    ea=mse(h-L['free_own'])
    a=om-ea[0];b=om-ea[1];j=om-ea[2]
    para=(a+j-b)*.5;orth=j-para
    comps=np.stack([para,orth,j])
    P={k:(e[k]-y)**2 for k in ['lex','hs0','hs8','hs14']}
    delta=P['lex']-P['hs14']
    checks=dict(share=control-(shared-x)**2,omit=om-err['eq_free_alias'],third=adv('eq_free'),
                ind=.5*(err['eq_free_ind']+err['eq_free_indrev'])-err['eq_free_alias'],gate=decline('eq_'),
                gain=delta[:,1,0],turn=delta[:,1,1])
    vals=np.stack(list(checks.values()),1)
    lo,hi=resample(vals)
    tests={k:dict(mean=v.mean(),lo=l,hi=u,strict=v[strict].mean(),wins=int((v.reshape(-1,8).mean(1)>0).sum()))for (k,v),l,u in zip(checks.items(),lo,hi)}
    def passes(keys,eq):
        return bool(all(tests[k]['lo']>0 and (not eq or tests[k]['strict']>0)for k in keys)and (not eq or strict.mean()>=.95))
    passed=[passes(['share'],False),passes(['omit','third','ind'],True),passes(['gate'],True),passes(['gain','turn'],False)]
    def harm(mask,k):
        v=L[k].argmax(1);w=L['free_omit'].argmax(1)
        return [int((mask&b).sum())for b in [v!=natural,(w!=natural)&(v==natural),(w==natural)&(v!=natural),good&(v!=natural)]]
    def subset(mask):
        if not mask.any():return None
        def ratio(v):return v[mask].mean()/om[mask].mean()
        def skill(v):return 1-ratio(v)
        lambda5=y[mask,:,0]
        return dict(n=int(mask.sum()),hit=int(good[mask].sum()),full=int(hit[mask].sum()),base=om[mask].mean(),
            avg=lambda5.mean(0).tolist(),r2=1-((shared-x)[mask]**2).mean()/control[mask].mean(),
            fraction=lambda5.mean(1).var()/lambda5.var(),angle=y[mask,1,1].mean(),orth=y[mask,1,2].mean(),
            skill={k:skill(v)for k,v in err.items()},adv=[ratio(adv(k))for k in ['free','g','eq_free','eq_g']],
            components=[ratio(v[1]-v[2])for v in comps],
            wins={k:harm(mask,k)for k in ['free_omit','free_alias','eq_free_alias','eq_free_third','eq_g_alias']},
            forecast={k:v[mask,1,:2].mean(0).tolist()for k,v in P.items()},
            centered={k:(v[mask,1,:2].reshape(-1,4,2,2).var(1).mean((0,1))).tolist()for k,v in
            {key:e[key]-y for key in P}.items()} if mask.reshape(-1,8).all(1).sum()*8==mask.sum() else None)
    np.savez(d/'matrix.npz',truth=y,base=base,shared=shared,strict=strict,goal=goal,dev=dev,components=comps,
             contrasts=vals,errors=np.stack(list(err.values())),**{'mask_'+k:v for k,v in m.items()})
    stats=dict(tests=tests,passed=passed,qual={k:subset(v) for k,v in m.items()},power=check_phase(.2,416,1,.05/12),
               baseMSE=control.mean(),otherMSE=((shared-x)**2).mean(),corr=np.corrcoef(y[:,:,0].T).tolist(),
               match=dict(n=int(strict.sum()),max=dev.max(1).tolist(),q95=np.quantile(dev,.95,axis=1).tolist(),
                          dose=np.median(t['doses'][-1].astype(float),axis=-1).tolist()),
               training=e['mask'].sum(1).tolist(),mse={k:v.mean(0).tolist()for k,v in P.items()})
    write(R/f'{tag}_metrics.json',stats)
    print(tag,passed,stats['match'],tests,flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:summary(tag)
