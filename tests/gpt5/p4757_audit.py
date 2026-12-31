"""From tokens and per-token scores, independently validate folds, perturbations and main estimates."""
from p4757_score import *
from p4754_predict import forecast
def audit(k,fp):
    d=R/k;doc=read(R/(k+'.json'));rows=read(R/'rows.json')
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
    assert len(rows)==len(doc['rows'])==1152 and doc['arms']==A
    assert all(not set(r[field]for r in rows[:TRAIN])&set(r[field]for r in rows[TRAIN:N]) for field in ('word',))
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    stages=read(d/'audit.json')
    assert stages['peak']<.03
    for j in stages['points']:
        h=np.load(d/f'h{j}.npy',mmap_mode='r')
        assert np.isfinite(h).all()
    x=np.load(d/'h14.npy')
    errors=[];grams=[]
    for j in doc['layers']:
        file=d/f'pred{j}.npz'
        assert read(d/f'lock{j}.json')['sha']==sha(file)
        assert (d/f'lock{j}.json').stat().st_mtime_ns<(d/'effects.npz').stat().st_mtime_ns
        pr=dict(np.load(file));w=np.load(d/f'write{j}.npz')
        assert len(set(pr['chosen'])|set(pr['ctrl']))==256
        assert set(np.argsort(-pr['rank'])[:128])==set(pr['new'])
        old=np.load(prior56/k/f'pred{j}.npz')
        for key in ['chosen','ctrl']:np.testing.assert_array_equal(pr[key],old[key])
        assert w['controlError']<1e-4
        zz=np.load(d/f'z{j}.npy',mmap_mode='r')[:,1,pr['chosen']]
        y=(zz-zz[np.arange(len(zz))^1])*.5
        np.testing.assert_array_equal(w['target'],y)
        for name,X in [('early',list(x)),('receiver',list(x)+[pr['input']])]:
            r=forecast([v[:TRAIN]for v in X],y[:TRAIN].astype(float),[v[TRAIN:]for v in X])
            errors.append(float(abs(r-pr[name][TRAIN:]).max()))
        np.testing.assert_array_equal(pr['wrong'][TRAIN:],np.roll(pr['receiver'][TRAIN:],4,axis=0))
        Y=np.stack([y[:N],pr['early'],pr['receiver'],pr['wrong']],1).astype(float)@w['W'].T.astype(float)
        m=Y@Y.transpose(0,2,1);g=w['gram'][:,[0,2,3,4]][:,:,[0,2,3,4]]
        grams.append(float(np.max(abs(g-m)/(1+np.sqrt(m.diagonal(axis1=1,axis2=2)[:,:,None]*m.diagonal(axis1=1,axis2=2)[:,None,:])))))
    assert max(errors)<1.e-4 and max(grams)<1.e-4,(errors,grams)
    a=np.load(d/'effects.npz');n=np.load(d/f"lens{stages['points'][-1]}.npz")
    z=np.load(d/'output.npz');f=np.load(d/'foil.npz');free=read(d/'free.json')
    for pack in (a,n,z,f):assert all(np.isfinite(v).all()for v in pack.values())
    assert a['lp'].shape==(16,2*N,3)
    assert np.array_equal(n['first'][0,:N,0],n['first'][0,N:2*N,0])
    assert np.array_equal(a['first'][:,:N,0],a['first'][:,N:,0])
    assert np.array_equal(a['first'][0,:N,1],z['tokens'][0,:,0])
    err=float(abs(a['lp'][0]-a['lp'][13]).max())
    assert err<.03
    assert (d/'forecast.json').stat().st_mtime_ns<(d/'effects.npz').stat().st_mtime_ns
    assert read(d/'forecast.json')['sha']==sha(d/'forecast.npz')
    discovery=np.load(d/'discovery.npz')['lp']
    np.testing.assert_allclose(discovery,a['lp'][:,np.r_[:TRAIN,N:N+TRAIN]],atol=.001)
    pr,ix,base=joint(x,discovery)
    p=np.load(d/'forecast.npz')
    np.testing.assert_allclose(pr,p['pred'],atol=1.e-6)
    np.testing.assert_array_equal(ix,p['pick'])
    assert np.max(abs(a['lp'][:,:N,0]-a['lp'][:,N:,0]))<.001
    counts=[]
    for i,r in enumerate(rows):
        item=json.loads(next(fp));v=doc['rows'][i]
        assert (item['id'],item['model'],item['text'],item['answer'])==(i,k,r['text'],r['answer'])
        ids=tok.encode(r['text']+r['answer']).ids
        assert ids[:-1]==v['ids'] and tok.encode(r['text']).ids==ids[:-3] and ids[-3:]==v['suffix']
        assert v['suffix']==n['target'][i].tolist()
        np.testing.assert_array_equal(item['lp'],n['lp'][0,i])
        if i<2*N:
            np.testing.assert_array_equal(item['arms'],a['lp'][:,i])
            np.testing.assert_array_equal(item['top2'],z['tokens'][:,i%N])
            np.testing.assert_array_equal(item['logits2'],z['values'][:,i%N])
        if TRAIN<=i<N:
            target=n['target'][i+N*(i%2)]
            val=free[i-TRAIN]
            assert val[0]==n['first'][0,i,0]
            for j in range(3):
                if val[:j]==target[:j].tolist():assert val[j]==n['first'][0,i+N*(i%2),j]
            counts.append(val==target.tolist())
    summary=read(R/(k+'_summary.json'));assert sum(counts)==summary['freeHit']
    true=[]
    for j,name in enumerate(A):
        score=a['lp'][j].astype(float)[:,1]
        m0=score[TRAIN:N:2]-score[TRAIN+N::2]
        m1=score[TRAIN+N+1::2]-score[TRAIN+1:N:2]
        h=summary['arms'][name]
        assert int(((m0>0)&(m1>0)).sum())==h['double']
        true.append((m0+m1)/2)
        assert abs(true[-1].mean()-h['r'][0])<1.e-8
    assert abs(np.mean(true[9]-true[3])-summary['ci']['rescue'][0])<1.e-8
    result=dict(peak=stages['peak'],predError=max(errors),gram=max(grams),trueReplay=err,free=sum(counts),cases=len(rows))
    print(k,result,flush=True)
    return result
if __name__=='__main__':
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    with (R/'case_results.jsonl').open(encoding='utf8')as fp:
        result={k:audit(k,fp)for k in MODELS}
        assert not fp.readline()
    write(R/'audit.json',result)
