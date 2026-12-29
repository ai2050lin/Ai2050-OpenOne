"""Independent arithmetic on the same machine, not an independent sample or reproduction."""
from p4725_score import *
def audit(tag):
    d=R/tag
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
    doc=read(R/f'{tag}.json');ds=doc['records']
    assert panel(tag,pairs)==doc
    log=(d/'progress.log').read_text()
    assert log.index('forecasts sealed')<log.index(' B14 ')<log.index(' B'+str(doc['model']['blocks']-4)+' ')
    f=read(d/'forecast.json')
    assert f['digest']==sha(d/'forecast.npz') and f['dev']==sha(prev/tag/'dev.npy')
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    fore=dict(np.load(d/'forecast.npz'))
    report=dict(forecast=max(abs(a-fore[k]).max()for k,a in forecast(d).items()))
    y=np.load(d/'scores.npy').astype(float)
    base=np.load(d/'base.npy');trace=np.load(d/'trace.npy')
    report['native']=abs(base[:len(ds)*8].reshape(y.shape[1:])-y[0]).max()
    assert y.shape==(23,324,2,2,2,17)and np.isfinite(trace).all()and np.isfinite(base).all()and report['native']<.005
    v=np.load(d/'paths.npz')
    for i,r in enumerate(ds):
        a,b=ds[v['cross'][i]],ds[v['wrong'][i]]
        assert a['i']==r['i']and (a['form']!=r['form'])==pairs[r['i']]['dual']
        assert b['i']!=r['i']and b['group']==r['group'] and b['form']==r['form']
    g,u,z=[v[k].astype(float)for k in ('G','U','d')]
    norm=lambda a:np.linalg.norm(a,axis=-1)
    cos=lambda a,b:(a*b).sum(-1)/norm(a)/norm(b)
    metric=np.stack([norm(g),norm(u),norm(z),cos(g,u),cos(g,z),cos(u,z),cos(g,g[:,:,::-1]),cos(u,u[:,:,::-1]),cos(z,z[:,:,::-1])],-1)
    report['geo']=np.max(abs(trace[-4,...,:9]-metric)/(1+abs(metric)))
    report['decomposition']=norm(g+u-z).max()/norm(z).max()
    assert report['geo']<.0001 and report['decomposition']<.0002
    keep=[i for i,r in enumerate(ds)if r['form']=='n'and r['group']=='fresh']
    r=read(d/'results.json')['main']
    errs=[]
    for q,cols in enumerate(ranges25):
        a=np.take(y[:,keep][...,q,:],cols,axis=-1)
        for c,cset in enumerate(ranges25):
            dist=(margins(np.take(y[:,keep][...,q,:],cset,axis=-1)-np.take(y[:1,keep][...,q,:],cset,axis=-1))**2).sum((1,2,4))
            score=(1-dist/dist[1]).mean(-1)
            for h,l,j,k in [(q,q,2,4),(1-q,1-q,12,13),(q,1-q,15,16),(1-q,q,17,18)]:
                errs.append(abs((score[k]-score[j])-r['cube'][h][l][q][c]))
        # Alternative identity for all pairwise margins.
        p=np.take(fore['h14'][:,keep][...,q,:],cols,axis=-1)
        err=p-a[:12]
        for j,e in enumerate((err[0],(err[2:10:2]-err[3:10:2])*.5)):
            rmse=np.sqrt(np.var(e,axis=-1).mean()*2*len(cols)/(len(cols)-1))
            errs.append(abs(rmse-r['pred'][q]['h14']['rmse'][j]))
        counts=np.zeros(3,int)
        for z,t in zip(a.reshape(23,-1,len(cols)).transpose(1,0,2),p.reshape(12,-1,len(cols)).transpose(1,0,2)):
            for j in range(2,6):
                truth=z[0].argmax()!=z[j].argmax()
                guess=t[0].argmax()!=t[j].argmax()
                counts+=[truth and guess,guess and not truth,truth and not guess]
        assert list(counts)==[r['pred'][q]['h14']['flip'][k] for k in ['tp','fp','fn']]
    report['rescoring']=max(errs)
    assert max(report['rescoring'],report['forecast'])<1e-7,report
    write(d/'readback.json',serialize(report))
    print(tag,report)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:audit(tag)

