"""Check pair assignment, forecasts, exposure chronology and effect accounting."""
from p4658_stats import *
def check(tag):
    early,res,late=[stage(tag,i)for i in (1,2,3)]
    idx=np.array([a['index']for a in objects])
    assert len(set(idx))==len(idx)
    rows=read(B/(tag+'.json'))[376:]
    ids=np.arange(len(rows)).reshape(2,-1,2)[:,idx]
    qualified=np.ones(size,bool)
    for key in tags:
        y=np.load(B/(key[0]+'1/scores.npy'))[:,idx]
        gold=np.array([a['gold']for a in objects])
        qualified&=(y.argmax(-1)==gold[:,None]).all((0,2))
    assert np.array_equal(qualified & qualified[np.arange(size)^1],both)
    for j in range(2):
        for i in range(size):
            assert objects[i]['bin']==objects[i^1]['bin']
            for f in range(2):
                a,b=[rows[ids[j,k,f]]for k in (i,i^1)]
                left,right=a['start'],a['end']
                assert (b['start'],b['end'])==(left,right)
                assert a['ids'][:left]==b['ids'][:left] and a['ids'][right:]==b['ids'][right:]
                assert a['ids'][left:right]!=b['ids'][left:right]
    forecast=np.load(B/(tag+'_forecast.npy'))
    assert np.isfinite(forecast).all() and np.all((forecast[...,2]>=0)&(forecast[...,2]<=1))
    # Verify all scores by alternate margin and Shapley definitions.
    scores=dict(zip(read(res/'spec.json'),np.load(res/'y.npy').astype(float)))
    cross=np.load(late/'paths.npz')
    report=read(B/(tag+'_rescue.json'))
    paths=read(B/(tag+'_paths.json'))
    def margins(z):return z[...,None,:]-z[...,:,None]
    def mse(z):return (margins(z)**2).mean((-1,-2))/2
    gap=[]
    for side in range(2):
        data=cross['cube'][:,side].astype(float)
        response=margins(data[:,:,1]-data[:,:,0])
        impact=response[7]-response[0]
        phi=np.zeros((3,*impact.shape))
        for order in itertools.permutations(range(3)):
            key=0
            for route in order:
                nxt=key|(1<<route)
                phi[route]+=(response[nxt]-response[key])/6
                key=nxt
        loss={k:mse(v[side]-scores['native'][side])for k,v in scores.items()}
        base=loss['erase']
        sec=mse((scores['plus'][side]-scores['minus'][side])/2)
        align=(loss['minus']-loss['plus'])/4
        # Full endpoints are not exactly symmetric. Recover A with the observed midpoint.
        middle=(scores['plus'][side]+scores['minus'][side])/2-scores['erase'][side]
        step=(scores['plus'][side]-scores['minus'][side])/2
        align+=(margins(middle)*margins(step)).mean((-1,-2))/2
        for sub,mask in subsets.items():
            def group_mean(v):return np.mean([v[(groups==g)&mask].mean() for g in set(groups[mask])])
            e=group_mean(base)
            for k,x in loss.items():
                gap.append(abs(1-group_mean(x)/e-report[side][sub]['R_'+k][0]))
            for key,amount in [('A',align),('B',sec)]:
                gap.append(abs(group_mean(amount)/e-report[side][sub][key][0]))
            total=group_mean((impact**2).mean((-1,-2)))
            for k,label in enumerate(read(late/'spec.json')):
                intervention=margins(cross['clamp'][k,side].astype(float)-data[7,:,1])
                remaining=group_mean(((impact+intervention)**2).mean((-1,-2)))
                gap.append(abs(1-remaining/total-paths[side][sub]['reverse_'+label][0]))
            for route,marginal in zip(['end','other','read'],phi):
                term=group_mean((marginal*impact).mean((-1,-2)))
                gap.append(abs(term/total-paths[side][sub]['share_'+route][0]))
    assert max(gap)<1e-8,max(gap)
    print(tag,len(gap),max(gap))
    write(B/(tag+'_audit.json'),dict(checks=len(gap),maxGap=float(max(gap))))
if __name__=='__main__':
    for tag in sys.argv[1:]or tags:check(tag)
