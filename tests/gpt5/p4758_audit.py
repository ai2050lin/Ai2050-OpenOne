"""Local verification of the actual contrasts, forecasts, outcomes and hashes."""
from p4758_score import *
def audit(k,f):
    d=R/k
    for p,h in read(d/'done.json').items():assert sha(d/p)==h
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    doc=read(R/f'{k}.json');assert doc['model']==describe(k)
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    h=[np.load(d/f'h{j}.npy')for j in (0,8,14)]
    ix=np.arange(N)
    errors=[];pair=[]
    for j in doc['layers']:
        origin=np.load(prior57/k/f'pred{j}.npz')
        z=np.load(d/f'z{j}.npy')
        file=d/f'forecast{j}.npz'
        assert sha(file)==read(d/f'lock{j}.json')['sha']
        x=np.load(file)
        for key,v in [('chosen','chosen'),('active','ctrl'),('new','new')]:np.testing.assert_array_equal(x[key],origin[v])
        a=z[:,x['chosen']];target=(a-a[ix^1]-a[ix^2]+a[ix^3])*.25
        np.testing.assert_array_equal(target,x['truth'])
        assert abs(target+target[ix^1]).max()<1e-5
        for n,y in enumerate([list(v)for v in h]+[list(h[-1])+[x['rec']]]):
            re=fit(y,target)
            errors.append(float(abs(x['y'][n]-re).max()))
        g=np.load(d/f'gram{j}.npz')
        assert float(g['error'])<1e-4
        v=np.stack([target,*x['y']],1).astype(float)@x['W'].astype(float).T
        w=v@v.transpose(0,2,1);u=g['gram'][:,[0,5,6,7,8]][:,:,[0,5,6,7,8]]
        pair.append(float((abs(w-u)/(1+np.sqrt(w.diagonal(axis1=1,axis2=2)[:,:,None]*w.diagonal(axis1=1,axis2=2)[:,None,:]))).max()))
    assert max(errors+pair)<.0001
    a=np.load(d/'output.npz');pred=np.load(d/'selection.npz')
    assert sha(d/'selection.npz')==read(d/'decision.json')['sha']
    assert (d/'decision.json').stat().st_mtime_ns<(d/'output.npz').stat().st_mtime_ns
    np.testing.assert_allclose(a['margin'][:,tr],pred['training'],atol=.001)
    est,pick=policy(h[-1],pred['training'])
    np.testing.assert_array_equal(pick,pred['pick'])
    np.testing.assert_allclose(est,pred['estimated'],atol=1e-6)
    assert all(np.isfinite(x).all()for x in a.values())
    assert abs(a['norm']).max()<.001
    assert (a['margin']>0).sum()==(a['rank']==1).sum()
    u=val(a['logits'],candidate(doc))[:,:,0]
    v=a['ids'];top=a['top']
    alt=top.copy()
    for i,row in enumerate(rows()):
        item=json.loads(next(f))
        assert item['id']==i and item['model']==k and item['prompt']==row['prompt']
        assert tok.encode(item['prompt']).ids==item['tokens']['ids']
        np.testing.assert_array_equal(item['first'],v[:,i,0])
        np.testing.assert_array_equal(item['margin'],a['margin'][:,i])
        alt[:,i][np.isin(v[:,i],doc['rows'][i]['target'])]=-np.inf
    np.testing.assert_allclose(u-alt.max(-1),a['margin'],atol=1e-5)
    assert abs(a['logits'][0]-a['logits'][9]).max()<.03
    free=read(d/'free.json')
    assert free['rows']==np.tile(test,3).tolist()
    assert free['arms']==np.r_[np.zeros(len(test)),np.full(len(test),3),np.array(choices)[pick[test]]].tolist()
    assert all(z[0]==v[arm,i,0]for z,i,arm in zip(free['tokens'],free['rows'],free['arms']))
    assert (v[0,test,0]!=v[3,test,0]).sum()==read(R/f'{k}_summary.json')['primary']['arms']['both']['changed']
    return dict(cases=N,forecasts=max(errors),projection=max(pair),replay=read(d/'audit.json')['peak'],trueRestore=float(abs(a['logits'][0]-a['logits'][9]).max()))
if __name__=='__main__':
    for p,h in read(R/'seal.json').items():assert sha(ROOT/p)==h
    with (R/'case_results.jsonl').open(encoding='utf8')as f:
        result={k:audit(k,f)for k in MODELS}
        assert not f.readline()
    print(result);write(R/'audit.json',result)
