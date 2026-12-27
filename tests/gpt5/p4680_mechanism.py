"""Original added control plus post hoc balanced decomposition for B28 products."""
from p4680_metrics import *

def revised(tag,arms,site):
    d=B/(tag[0]+'r')
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    raw=np.load(d/'revised.npz')
    valid=raw['ix']
    assert np.array_equal(np.where(site['valid'])[0],valid)
    table=read(B/'revised.json')[tag]
    assert np.array_equal([table[i] for i in valid],raw['donors'])
    for k in ('equal1','equal2','other1','other2'):
        arms[k][valid]=raw[k]

def split_energy(x):
    # Re-index rows within each group by source, goal, narrative order and requested role.
    h=x[:1536].reshape(24,4,4,2,2,-1).copy()
    h[:,:,:,:,0]=h[:,:,:,:,0].swapaxes(1,2).copy()
    per_grid=h.mean((1,2),keepdims=True)
    question=per_grid.mean(0,keepdims=True)
    first=h.mean(2,keepdims=True)-per_grid
    second=h.mean(1,keepdims=True)-per_grid
    mix=h-per_grid-first-second
    terms={'common':question.mean((3,4),keepdims=True),'form':question-question.mean((3,4),keepdims=True),
        'set':per_grid-question,'source':first,'target':second,'interaction':mix}
    power=lambda v:(v*v).sum(-1).mean()
    result={name:float(power(a)/power(h)) for name,a in terms.items()}
    assert abs(sum(result.values())-1)<1e-6
    return result

def analyze(tag):
    rows,z,anon,arms,site,pred,keys=load(tag)
    revised(tag,arms,site)
    source,target=classes(rows)
    ix=np.arange(len(rows))
    groups=np.array([r['group'] for r in rows])
    valid=site['valid']
    extra=Group(groups//2,valid)
    mat=(groups<24)&(source!=target)
    main=Group(groups,mat)
    test=Group(groups,groups<24)
    margin=lambda key:endpoint(arms[key],source,target)['margin']
    effect=np.mean([margin('equal'+k)-margin('other'+k) for k in ['1','2']],axis=0)
    same=margin('ut')-margin('uc')
    win=lambda key:(arms[key].argmax(1)==target).astype(float)
    gap=np.mean([win('equal'+k)-win('other'+k) for k in ['1','2']],axis=0)
    report=dict(transfer=dict(rows=int(valid.sum()),groups=extra.n,different=extra.stat(effect),
                identical=extra.stat(same),difference=extra.stat(same-effect),win=extra.stat(gap)))
    selected,control=site['ids']
    dev=np.load(B/(tag[0]+'t')/'site.npz')
    activity=dev['activity']
    norm=site['norm'][selected].astype(float)
    report['activity_ratio']=np.quantile(activity[control]/activity[selected],[0,.5,1]).tolist()
    gate,up=[site[k].astype(float) for k in ('gate','up')]
    for arm in ['plus','joint']:
        g,u=[site[arm+k].astype(float) for k in ('Gate','Up')]
        terms=[(g-gate)*up,gate*(u-up),(g-gate)*(u-up)]
        delta=site[arm+'Delta'].astype(float)
        err=abs(sum(terms)-delta).max()
        scale=abs(delta).max()
        assert err/scale<.0001
        denom=sq(delta*norm)
        result=dict(formula_relative=float(err/scale),shares=[test.stat((delta*v*norm**2).sum(1),denom) for v in terms],
            components=split_energy(delta*norm),control=split_energy(site[arm+'Control'].astype(float)*site['norm'][control]),
            scores=split_energy(center(arms[arm]-arms['base'])))
        # Compare full native response to the same residual input on the 64-unit subset.
        if arm=='plus':
            def subtract(x):
                v=x[:1536].reshape(384,4,-1)
                return np.concatenate([(v-v.mean(0)).reshape(1536,-1),np.zeros_like(x[1536:])])
            y=subtract(delta)*norm
            result['forecast']={}
            for k,p in pred.items():
                result['forecast'][k]=test.stat(sq(y)-sq(y-subtract(p[:,110:])*norm),sq(y))
            # Same +d, same roles and sentence order. Decompose one preselected unit.
            result['example_unit']=int(selected[0])
            result['example']=[[i,gate[i,0],up[i,0],g[i,0],u[i,0],delta[i,0]] for i in [4,8,12,16]]
        report[arm]=result
    report['direct']=dict(own=main.stat(margin('joint')-margin('order')),target=main.stat(same),
        target_raw=main.stat(margin('utRaw')-margin('ucRaw')),
        equal=main.stat(win('ut')-win('uc')),free=main.stat(np.sqrt(sq(center(arms['joint']-z[ix^1])))))
    # Extra donor arms contain self-placeholders outside their mask. Keep only valid observations.
    for k in ['equal1','equal2','other1','other2']:
        report['transfer'][k]=extra.stat(margin(k))
    write(B/f'{tag}_mechanism.json',report)

if __name__=='__main__':
    for tag in sys.argv[1:] or models:analyze(tag)
