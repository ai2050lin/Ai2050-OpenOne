from p4728_score import *
def audit(tag):
    d=R/tag
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    for file,digest in read(d/'done.json').items():assert sha(d/file)==digest
    for file,digest in read(d/'prediction.json')['hashes'].items():assert sha(d/file)==digest
    lines=(d/'progress.log').read_text().splitlines()
    assert next(i for i,x in enumerate(lines) if 'predictions sealed'in x)<next(i for i,x in enumerate(lines)if x.split()[2]=='B14')
    doc=read(R/f'{tag}.json')
    out={}
    for fmt,style in enumerate(['reported','typical']):
        idx=np.array(doc['indices']).reshape(2,-1)[fmt]
        for j,r in enumerate(idx):
            i=j//32;g=j//8%4;s=j//2%2;f=j//4%2
            row=doc['rows'][r]
            assert (i,pairs4[g][s],['n','alias'][f],j%2,fmt)==tuple(row[k]for k in ['i','side','form','q','fmt'])
        st=np.load(d/f'stages{fmt}.npy').astype(float)
        b=st[-1,1:9][:,:,words]
        diff=(b[::2]-b[1::2])*.5
        p,q=np.triu_indices(15,1)
        diff=(diff[:,:,p]-diff[:,:,q]).transpose(1,0,2)
        y=diff@diff.transpose(0,2,1)/15
        H=shape(y)
        z=np.load(d/f'target{fmt}.npz')
        length=np.load(d/f'source{fmt}.npz')['length']
        logScale=np.log(y.trace(axis1=1,axis2=2)/np.repeat(length.astype(float),8)**2)
        err=[np.max(abs(z['H'].reshape(H.shape)-H)),np.max(abs(z['logScale'].flatten()-logScale))]
        s=read(d/'score.json')[style]
        with np.load(d/'forecast.npz')as pred:
            for k in methods:
                h=pred[k+'_H'].reshape(2,-1,4,4)[fmt]
                assert np.min(np.linalg.eigvalsh(h))>=-1e-10
                err.append(abs(s['H']['rms'][k]-np.linalg.norm(H-h)/np.sqrt(len(h))))
                # Independent reference change by matching actual input indices.
                a=np.empty_like(H);c=np.empty_like(H)
                u=(np.arange(len(idx))//8)%4<2
                a[idx[u]%2048]=H[u]-h[u];c[idx[~u]%2048]=H[~u]-h[~u]
                err.append(abs(np.linalg.norm(a[:2048]-c[:2048])/np.sqrt(2048)-s['ref']['rms'][k]))
        assert max(err)<1e-7,max(err)
        out[style]=dict(error=max(err),n=len(h),minimum=np.min(np.linalg.eigvalsh(H)))
    write(d/'readback.json',summarize(out));print(tag,out)
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:audit(t)
