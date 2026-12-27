"""Independent score, token, training and bootstrap point checks; no CUDA imports."""
from p4688_panel import *
def inspect(tag):
    d=B/tag[0]
    train=B/(tag[0]+'t')
    note=read(d/'lock.json')
    assert note['digest']==sha(d/'forecast.npz')and note['weights']==sha(d/'weights.npz')
    assert note['train']==sha(train/'done.json')and note['code']==sha(ROOT/'tests/gpt5/p4688_predict.py')
    for k,h in note['features'].items():assert h==sha(d/f'f{k}.npy')
    log=(d/'progress.log').read_text()
    assert log.index(' B13 ')<log.index(' forecast-locked ')<log.index(' B14 ')
    tok=Tokenizer.from_file(str((G if tag=='glm'else Q)/'tokenizer.json'))
    for lab,ids in zip(colors,read(P/f'p4609/{tag}.json')['colors'],strict=True):
        assert all(tok.decode([u]).strip().lower().replace('grey','gray')==lab for u in ids)
    for stage,path in [('test',d),('dev',train)]:
        r=read(B/f'{tag}_{stage}.json')
        for j,row in enumerate(r):
            assert tok.encode(row['text']).ids==row['ids'] and row['id']==j
            assert tok.decode(row['ids'][row['lo']:row['hi']]).strip()==row['name']
            assert row['ids'][:-4]==r[j^1]['ids'][:-4]
        assert len(r)==(1152 if stage=='test'else 384)
        for p in path.glob('*.npy'):
            u=np.load(p,mmap_mode='r')
            for batch in np.array_split(u,min(len(u),32)):assert np.isfinite(batch).all()
    def targets(path):
        z=np.load(path/'arms.npz')
        w=np.load(path/'direct.npy')
        x=np.stack([np.sum(w[14:],axis=(0,2),dtype=float),(z['high'].astype(float)-z['low'])*5,z['base'],z['on']],1)
        return x-x.mean(2,keepdims=True)
    source=targets(train)
    source=source[np.arange(len(source))%12<4]
    pred=np.load(d/'forecast.npz')
    weights=np.load(d/'weights.npz')
    for level in weights:
        estimate=pred['base'][:,:4]+np.einsum('ij,jkl->ikl',weights[level],source-pred['base'][:len(source),:4])
        assert np.max(abs(estimate-pred[level][:,:4]))<1e-5
    m=read(B/f'{tag}_metrics.json')['newFrame']
    actual=targets(d)
    valid=np.arange(len(actual))%12//2==2
    checked={}
    for level in pred:
        def squares(x):
            val=x[valid].reshape(96,2,4,11)
            val-=val.sum(0)/96
            return (val**2).sum((0,1,3))
        gain=1-squares(pred[level][:,:4]-actual)/squares(actual)
        assert np.allclose(gain,[m[level]['metrics'][k]['gain'][0]for k in ['W','G','Y','on']],atol=1e-5)
        pairs=0
        for a,b in zip(actual[valid,2],pred[level][valid,2]):
            pairs+=sum((a[j]>a[k])==(b[j]>b[k])for j in range(11)for k in range(j+1,11))
        assert abs(pairs/10560-m[level]['pairs'][0])<1e-6
        checked[level]=dict(pairs=int(pairs),gain=gain.tolist())
    print(tag,checked['14'])
    return checked
if __name__=='__main__':
    data={tag:inspect(tag)for tag in (sys.argv[1:]or models)}
    if len(data)==2:write(B/'review.json',data)
