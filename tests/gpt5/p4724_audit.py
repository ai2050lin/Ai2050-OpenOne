"""Read back all retained inputs, verify frozen predictions and re-score in pairwise coordinates."""
from p4724_score import *
def verify(tag):
    doc=read(R/f'{tag}.json');path=R/tag
    assert doc24(tag,pairs)==doc and make()==pairs
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
    for f,h in read(path/'done.json').items():assert sha(path/f)==h
    assert read(path/'plan.json')['seal']==sha(R/'seal.json')
    D=doc['model']['blocks'];ds=doc['records'];dev=sum(r['split']=='dev'for r in ds)
    story=(path/'progress.log').read_text()
    assert story.index('dev B'+str(D-1)+' ')<story.index('prediction sealed')<story.index('test B'+str(D-4)+' ')
    assert read(path/'forecast.json')['dev']==sha(path/'dev.npy')
    digest={};trace=np.load(path/'trace.npy')
    base=np.load(path/'base.npy')
    assert trace.shape==(D,len(ds),2,2,9) and np.isfinite(base).all()
    for name,v in predict(path,dev,ds).items():
        err=float(np.max(abs(v-np.load(path/'forecast.npz')[name])))
        assert err<1e-7
        digest[name+'_prediction']=err
    for part,lo,hi in [('dev',0,dev),('test',dev,len(ds))]:
        z=np.load(path/f'{part}.npy')
        t=np.load(path/f'{part}_paths.npz')
        e=base[lo*8:hi*8].reshape(z.shape[1:])
        digest[part+'_baseline']=float(np.max(abs(z[0]-e)))
        assert digest[part+'_baseline']<.005
        for j,r in enumerate(ds[lo:hi]):
            other=ds[int(t['cross'][j])+lo];wrong=ds[int(t['wrong'][j])+lo]
            assert other['i']==r['i'] and (other['form']!=r['form'])==pairs[r['i']]['dual']
            assert wrong['i']!=r['i'] and wrong['form']==r['form']
        g,u,d=[v.astype(float) for v in [t['G'],t['U'],t['d']]]
        norm=lambda v:np.sqrt(np.sum(v**2,-1))
        cos=lambda a,b:(a*b).sum(-1)/(norm(a)*norm(b))
        direct=np.stack([norm(g),norm(u),norm(d),cos(g,u),cos(g,d),cos(u,d),cos(g,g[:,:,::-1]),cos(u,u[:,:,::-1]),cos(d,d[:,:,::-1])],-1)
        digest[part+'_trace']=float(np.max(abs(direct-trace[-4,lo:hi])/(1+abs(direct))))
        assert digest[part+'_trace']<.0001
        digest[part+'_decomp']=float(norm(g+u-d).max()/norm(d).max())
        assert digest[part+'_decomp']<.0002
    sub,mask=subsets(tag,doc)
    y=np.load(path/'test.npy').astype(float)[:,mask['latin']]
    r=read(path/'results.json')
    sums=[]
    for q,(a,b) in enumerate(limits):
        i,j=np.triu_indices(b-a,1)
        rows=y[...,q,a:b]
        err=rows-rows[:1]
        energy=np.square(err[...,i]-err[...,j]).sum((1,2,4))
        sums.append(1-energy/energy[1])
    check=np.stack(sums,2).mean((1,2))
    digest['recover']=max(abs(float(check[k])-v) for k,v in enumerate(r['recovery']['latin']['R'])if v is not None)
    assert digest['recover']<1e-7
    x=np.load(path/'forecast.npz')['h14'][:,mask['latin']]
    losses=[];flips=np.zeros(3,int)
    for i,p in enumerate([pairs[d['i']]for d in sub if d['form']=='n']):
        for j,obj in enumerate(p['pair']):
            for f in range(2):
                for q,(a,b)in enumerate(limits):
                    obs=y[:,i,j,f,q];est=x[:,i,j,f,q]
                    good=[vocab.index(c)for c in obj['gold'][3*q]]
                    alt=max((k for k in range(a,b)if k not in good),key=lambda k:obs[0,k])
                    for t in [2,4]:
                        loss=est-obs
                        u=(loss[t]-loss[t+1])*.5
                        losses.append((u[good].mean()-u[alt])**2)
                        for l in [t,t+1]:
                            change=lambda s:s[l,a:b].argmax()!=s[0,a:b].argmax()
                            truth=change(obs);pred=change(est)
                            flips+=np.array([int(truth),int(truth and pred),int(pred and not truth)])
    metric=r['predictions']['latin']['h14']
    assert list(flips)==[metric['flips'][k]for k in ['changed','tp','fp']]
    digest['rmse']=abs(float(np.sqrt(np.mean(losses)))-metric['rmse'])
    assert digest['rmse']<1e-8
    write(path/'readback.json',digest)
    print(tag,digest)
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:verify(tag)
