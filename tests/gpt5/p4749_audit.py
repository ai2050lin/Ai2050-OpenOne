"""Local independent arithmetic replay, before releasing any path claims."""
from p4749_score import *
from p4749_predict import predict
from itertools import permutations
def audit(k):
    folder=R/k;d=read(R/(k+'.json'));r=read(R/(k+'_results.json'))['new']
    for n,h in read(folder/'done.json').items():assert sha(folder/n)==h,n
    assert read(folder/'plan.json')['seal']==sha(R/'seal.json')
    pred=read(folder/'prediction.json')
    assert sha(folder/'train.npz')==pred['train'] and sha(folder/'forecast.npz')==pred['sha']
    costs=np.load(folder/'energy.npz')['lengths']
    assert np.isfinite(costs).all() and costs.min()>0
    assert np.max(abs(costs[:,:,1:]/costs[:,:,:1]-1))<.001
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    for part in ['train','test']:
        rows=d[part]
        assert all(tok.encode(v['text']).ids==v['ids'] for v in rows)
        with np.load(folder/(part+'.npz'))as f:
            y=f['logits'].astype(float)
            assert all(np.isfinite(f[a]).all()for a in f.files)
            assert np.abs(f['kl'][0]).max()<1e-5
            assert np.min(f['kl'])>-.0001
            cols=np.array(d['cols'])[:,0]
            tied=np.isin(f['tokens'][...,0],cols)
            if tied.any():assert abs(f['values'][...,0][tied]-y.max(-1)[tied]).max()<.001
            if part=='train':train=y.copy()
    ii,jj=np.triu_indices(11,1)
    delta=lambda v:v[...,ii]-v[...,jj]
    gap=delta(y)
    m=len(rows)//2
    truth=(gap[2:17,m:]-gap[1,m:]).transpose(1,0,2)
    e=np.mean((gap[:,m:]-gap[0,m:])**2,(1,2))
    np.testing.assert_allclose(e,r['E'],atol=1e-8)
    sh=np.zeros(4)
    for order in permutations(range(4)):
        a=1
        for b in order:
            sh[b]+=(e[a]-e[a+2**b])/24;a+=2**b
    np.testing.assert_allclose(sh*100/e[1],r['shapley'],atol=1e-7)
    y0=np.array([v['gold']for v in rows[m:]])
    assert list((y[:,m:].argmax(-1)==y0).sum(1))==r['acc']
    def get(stage):
        with np.load(folder/(stage+'Early.npz')) as ar:return [ar[j]for j in ar.files]
    fit=get('train');test=get('test')
    sample=[1,17,m+23,2*m-1]
    # Predict four recipients with all test neighbours removed.
    one=predict(fit,[z[sample]for z in test],train.astype('f'))
    err={}
    with np.load(folder/'forecast.npz')as f:
        for key in f.files:
            err[key]=float(abs(one[key]-f[key][sample]).max())
            assert err[key]<1e-4
            risk=np.mean((truth-delta(f[key][m:].astype(float)))**2)
            np.testing.assert_allclose(risk,r['risk'][key],atol=1e-7)
    return dict(forecastSubsetError=err,minNorm=float(costs.min()),explicitMSE=float(e[1]),fullMSE=float(e[16]),pairCount=len(ii),maxDiff=float(abs(e-r['E']).max()))
def pack():
    hashes=read(R/'seal.json')
    for f,h in hashes.items():assert sha(ROOT/f)==h,f
    check_write(R,1<<30)
    tests={k:audit(k)for k in MODELS}
    write(R/'audit.json',tests)
    print(tests)
if __name__=='__main__':
    if len(sys.argv)>1:
        for k in sys.argv[1:]:print(audit(k))
    else:pack()
