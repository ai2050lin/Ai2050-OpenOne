"""Rebuild inputs, predictions, order and discrete counts without GPU."""
import json
from p4709_panel import *
def audit(tag):
    f=R/tag[0]
    for mark in ('initial','surface','done'):
        for name,digest in read(f/(mark+'.json')).items():assert sha(f/name)==digest,name
    assert read(f/'plan.json')['seal']==sha(R/'seal.json')
    times=[p.stat().st_mtime_ns for p in [R/'seal.json',f/'initial.json',f/'anchors.npz',f/'surface.json',f/'held.npy',f/'cal.npy',f/'done.json']]
    assert all(a<b for a,b in zip(times,times[1:]))
    doc=read(R/f'{tag}.json')
    assert doc==make(tag,read(R/'groups.json'))
    assert len({r['text'] for r in doc['train']+doc['rows']+doc['oldverb']+doc['oldname']})==1920
    tech=max(read(f/'audit.json').values());assert tech<.005
    v=np.load(f/'anchors.npz');a=v['y'].astype('d')
    y=np.load(f/'held.npy').astype('d')
    assert a.shape==(9,384,11) and y.shape==(27,384,11)
    assert np.isfinite(y).all()and np.isfinite(a).all()
    pred=np.load(f/'initial.npz');surf=np.load(f/'surface.npz')
    t=np.load(prev08/tag[0]/'endpoints.npz')
    target=np.vstack((t['exact'],t['base'][256:])).astype('d')
    target-=target.mean(1,keepdims=True)
    errs=[]
    def compare(x,y):
        e=np.max(abs(x-y));assert e<2.e-8,e
        errs.append(e)
    for k in (0,8,14):
        g=np.load(f/f'grams{k}.npz')
        z=(g['name']+g['diff']+g['tail']+g['q']+g['ctx'])*.2
        for mode,H in [('full',z*(1+z)),('plain',(g['name']+g['ctx'])*.5),('last',g['tail'])]:
            gram=H[:,:576];rest=H[:,576:]
            # Eliminate intercept by centring feature columns for the dual.
            def orth(b):
                q=b-b.mean(0)
                return q-q.mean(1,keepdims=True)
            train=orth(gram)
            cross=rest-gram.mean(1,keepdims=True)
            cross=cross-cross.mean(0)
            w=np.linalg.solve(train+np.eye(576)/20,target-target.mean(0))
            compare(target.mean(0)+cross.T@w,pred[mode+str(k)])
    ac=a-a.mean(-1,keepdims=True)
    for j,(x,z) in enumerate(hold):
        i=int(x>.5);l=int(z>.5)
        b,c=2*x-i,2*z-l
        k=i*3+l
        compare((ac[k]*(1-c)+ac[k+1]*c)*(1-b)+(ac[k+3]*(1-c)+ac[k+4]*c)*b,surf['local'][j])
    if (R/f'{tag}_metrics.json').exists():
        m=read(R/f'{tag}_metrics.json')
        p,r=np.triu_indices(11,1)
        def rmse(u,v):
            h=u-v
            return ((h[...,p]-h[...,r])**2).mean()**.5
        yy=v['natural'][576:960].astype('d')
        for mode in pred.files:
            compare(rmse(yy,pred[mode][:384]),m['initial']['primary'][mode]['gapRMSE'])
        for name,border in [('interp',True),('extra',False)]:
            take=[i for i,q in enumerate(hold)if (min(q)>=0)==border]
            actual=y[take];prev=a[0].argmax(1);z=actual.argmax(-1)
            top=np.argpartition(a[0],-2)[:,-2:]
            for mode in surf.files:
                forecast=surf[mode][take];w=forecast.argmax(-1)
                d=m['dose'][name][mode]
                compare(rmse(actual,forecast),d['gapRMSE'])
                assert (z==w).sum()==d['hit']
                for e,v1,v2 in [('flip',z!=prev,w!=prev),('third',(z[...,None]!=top).all(-1),(w[...,None]!=top).all(-1))]:
                    assert (v1&v2).sum()==d[e]['tp'] and (v1&~v2).sum()==d[e]['fn'] and (~v1&v2).sum()==d[e]['fp']
        lines=[json.loads(line)for line in (R/f'{tag}_cases.jsonl').read_text('utf8').splitlines()]
        assert len(lines)==384
        assert all(len(r['grid'])==36 and r['text']==doc['rows'][i]['text']for i,r in enumerate(lines))
    print(tag, 'hash, order, grid, independent calculations OK',len(errs),max(errs),'GPU',tech)
if __name__=='__main__':
    old.verify(R/'seal.json')
    if (R/'final.json').exists():old.verify(R/'final.json')
    for tag in sys.argv[1:]or MODELS:audit(tag)
