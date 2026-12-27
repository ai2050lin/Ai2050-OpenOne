"""Independent FP64 reconstruction of hs20 predictions; all-row pairing audit."""
from p4683_panel import *
def check(tag):
    target=B/tag[0]
    oldpath=dev/tag[0]
    f=np.load(B/f'{tag}_fit.npz')
    panel=read(B/f'{tag}.json')
    rows=panel['rows'][:panel['n']]
    train=read(dev/f'{tag}_test.json')['rows'][:1536]
    tok=Tokenizer.from_file(str((Q if tag=='qwen' else G)/'tokenizer.json'))
    for i,r in enumerate(rows):
        assert tok.encode(r['text']).ids==r['ids']
        assert r['name']==rows[i^1]['name']
        assert rows[i^2]['order']!=r['order'] and rows[i^2]['inner']==r['inner']
        assert sorted(rows[i^2]['ids'])==sorted(r['ids'])
        assert r['ids'][r['end']:]==rows[i^2]['ids'][r['end']:]
        assert rows[i^4]['name']==r['name'] and rows[i^4]['frame']!=r['frame']
        for a,role in enumerate(('coating','core')):
            lo,hi=r['mat'][a]
            assert tok.decode(r['ids'][lo:hi]).strip()==r['name'].split(role+' of ')[1].split(' and a ')[0]
        assert len(rows[i^1]['ids'])==len(r['ids'])
    k=20
    m=len(train)
    def norm(v):return v/np.maximum(1e-12,np.sqrt((v*v).sum(-1,keepdims=True)))
    def gram(v):
        z=norm(v.astype(float))
        z=norm(z-z[:m].mean(0))
        return z@z[:m].T
    trainx=np.load(oldpath/'x20.npy',mmap_mode='r')[:m]
    valx=np.load(target/'x20.npy',mmap_mode='r')
    gramlist=[gram(np.concatenate((v,w))) for v,w in zip(trainx.transpose(1,0,2),valx.transpose(1,0,2))]
    ids=np.arange(m+len(rows))
    parts=np.array([int(r['inner']) for r in train+rows])
    data=f['tok']
    gs=gram(data[ids,parts])
    gt=gram(data[ids,1-parts])
    res={}
    Y=f['target'].astype('d')
    pred=np.load(target/'forecast20.npz')
    for name,c in [('mean',sum(gramlist[:2])/2),('role',(sum(gramlist)+2*gs+3*gt)/10)]:
        kernel=(c+c*c)/2
        estimate=Y.mean(0)+kernel[m:]@np.linalg.solve(kernel[:m]+np.eye(m)*.1,Y-Y.mean(0))
        err=abs(estimate-pred[name])
        res[name]=[float(err[:,:44].max()),float(err[:,44:].max())]
        assert err.max()<.005,res
    print(tag,res,flush=True)
    if not (target/'done.json').exists():return
    z=np.load(target/'arms.npz')
    scores=np.load(target/'scores.npy')
    check=read(B/f'{tag}_summary.json')
    for k in ['J','order','align','sham','shift','raw','bodyK','tailV','plus000','plus111','order111','order000']:
        out=z[k]
        margin=[]
        for i,r in enumerate(rows):
            if r['a']==r['b']:continue
            t=r['outer'] if r['inner'] else r['inside']
            margin.append(out[i,t]-max(v for j,v in enumerate(out[i]) if j!=t))
        assert len(margin)==1152 and abs(np.mean(margin)-check['effects'][k]['m'][0])<1e-5
    site=np.load(target/'site.npz')
    delta=np.load(target/'delta.npy',mmap_mode='r')
    flags=[]
    for units,scale in zip(f['sel'],f['scale']):
        x=delta[:,units].reshape(24,3,3,2,2,2,64)
        cnt=0
        for j in [0,1]:
            one=x[...,j,:]
            y=np.roll(one,1,axis=2-j)
            cnt+=int(((one*y<0)&(abs(one)>=.1*scale)&(abs(y)>=.1*scale)).sum())
        flags.append(cnt)
    assert np.allclose(np.array(flags)/110592,[r[0] for r in check['cells']['plus1']['rates']])
    res.update(sign=flags,rows=len(rows),time=time.strftime('%F %T'))
    write(B/f'{tag}_audit.json',res)
if __name__=='__main__':
    for tag in sys.argv[1:] or models:check(tag)
