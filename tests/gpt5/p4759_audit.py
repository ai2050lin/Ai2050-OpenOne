"""Validate tokenization, absence of training leakage, interventions and numerical readback."""
from p4759_score import *
def verify(k,fp):
    d=R/k;doc=read(R/f'{k}.json');at=doc['at']
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    for key,val in read(d/'done.json').items():assert sha(d/key)==val
    assert describe(k)==doc['model'] and doc['arms']==A
    assert read(d/'lock.json')['sha']==sha(d/'pred.npz')
    assert (d/'lock.json').stat().st_mtime_ns<(d/'phrases.npz').stat().st_mtime_ns
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    raw,lp,full,mean,body=logits(k)
    assert lp.shape[:3]==(len(A),N,4)
    assert np.isfinite(lp).all()
    restored=float(abs(lp[0]-lp[11]).max())
    replay=read(d/'audit.json')['peak']
    assert max(replay,restored)<.03
    rr=prompts();assert read(R/'rows.json')==rr
    mat=np.load(d/'intervention.npz');ed=mat['delta']
    y=np.load(d/f'h{at}.npy')[-1]
    goal=interaction(y)
    assert abs(goal+goal[np.arange(len(y))^2]).max()<.0001
    np.testing.assert_allclose(ed[2],-2*goal[T:],atol=.00005)
    swap=y[T:][np.arange(N)^1]
    np.testing.assert_allclose(y[T:]+ed[4],swap,atol=.001)
    error=0.;pred=np.load(d/'pred.npz')['y']
    for j,n in enumerate([0,8,14]):
        h=np.load(d/f'h{n}.npy')
        recompute=fit(h,goal)
        error=max(error,float(abs(pred[j]-recompute).max()))
        for z in h[:2]:
            assert abs(interaction(z)).max()<.002
    assert error<1e-4
    assert float(mat['scaleError'])<1.e-4
    control=norm(ed[2])
    armerr=max(float((abs(norm(ed[i]-ed[2])-control)/(1+control)).max())for i in range(5,11))
    assert armerr<.0001
    for j in (0,1):
        np.testing.assert_allclose(ed[12+j]-ed[2],2*pred[-1,j],atol=.0001)
    free=read(d/'free.json')
    assert np.array_equal(np.array(free['tokens'])[:,0].reshape(len(freeArms),-1),raw['first'][freeArms][:,test,0])
    clipped=fragments(k)
    for i,row in enumerate(rr):
        x=json.loads(next(fp))
        assert row['text']==x['text'] and x['id']==i and x['model']==k
        assert tok.encode(x['text']).ids==x['tokens']['ids']
        if i<T:continue
        j=i-T;scores=[]
        np.testing.assert_array_equal(lp[:,j],x['lp'])
        for a,b in enumerate(row['defs']):
            tail=tok.encode(x['text']+b).ids[len(x['tokens']['ids']):]
            assert tail==raw['tokens'][4*j+a,:len(tail)].tolist() and len(tail)==int(raw['mask'][4*j+a].sum())
            scores.append(lp[:,j,a,:len(tail)].sum(1))
        check=np.maximum(scores[0],scores[1])-np.maximum(scores[2],scores[3])
        np.testing.assert_allclose(x['margin'],check,atol=1e-7)
        if j%8>=4:
            assert x['free']==clipped[:,np.where(test==j)[0][0]].tolist()
    return dict(rows=len(rr),maxReplay=replay,restore=restored,forecast=error,match=armerr)
if __name__=='__main__':
    for key,val in read(R/'seal.json').items():assert sha(ROOT/key)==val
    with (R/'case_results.jsonl').open(encoding='utf8')as fp:
        result={k:verify(k,fp)for k in MODELS}
        assert not fp.readline()
    write(R/'audit.json',result);print(result)
