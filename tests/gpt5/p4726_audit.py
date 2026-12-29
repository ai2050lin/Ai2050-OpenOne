from p4726_score import *
def verify(tag):
    d=R/tag;doc=read(R/f'{tag}.json')
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    assert doc==panel(tag,pairs)
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    assert read(d/'forecast.json')['digest']==sha(d/'forecast.npz')
    log=(d/'progress.log').read_text()
    assert log.index('forecasts sealed')<log.index(' B14 ')<log.index(' B'+str(doc['model']['blocks']-4)+' ')
    forecast=np.load(d/'forecast.npz')
    errors={'forecast':max(abs(forecast[k]-v).max()for k,v in predict26(d).items())}
    z=np.load(d/'stages.npy').astype(float)
    base=np.load(d/'base.npy');v=np.load(d/'source.npz')
    assert z.shape==(4,2,14,3072,17) and np.isfinite(z).all()
    assert np.isfinite(base).all()and len(base)==4608
    errors['natural']=abs(z[-1,0,13]-base[:3072]).max()
    errors['back']=abs(z[-1,0,11]-z[-1,0,13]).max()
    errors['scale']=abs(np.linalg.norm(v['d'][:,1].astype(float),axis=-1,keepdims=True)/v['length']-1).max()
    # Under a fixed final RMS denominator, the same physical direction has identical
    # candidate projections up to a per-context scalar. Check directions via pooled cosine.
    a=reshape(z[0,1])
    vec=(a[1:11:2]-a[2:11:2]).reshape(5,len(pairs),16,-1)
    vec=unit(vec)
    errors['fixedDirection']=abs(vec-vec[:,:,:1]).max()
    assert errors['fixedDirection']<.01
    report=read(d/'effects.json')
    # Recompute energy from the 105 margins in lieu of the centered 15 scores.
    energy_err=[];pred_err=[]
    for group,ids in groups.items():
        for k,x in list(enumerate(z[:,0]))+list(dict(np.load(d/'clamps.npz')).items()):
            name='L'+str(k)if type(k)==int else k
            x=x.reshape(len(x),192,2,2,2,2,17)[:,ids,0].astype(float)
            a=margins(np.take(x[1:5:2]-x[2:5:2],words,axis=-1))
            aa=(a*a).sum((1,2,3,5))
            r=(aa[1]-aa[0])/(aa[0]+aa[1])
            energy_err.append(abs(np.diff(r)[0]-report[group]['latin']['modes'][name]['contrast'][0]))
        actual=reshape(z[-1,0])[13,ids,0,:,:,0,:11]
        est=forecast['h14'][0,ids*2,:,:,0,:11]
        e=center(est-actual)
        m=np.array([(e[:,0]+e[:,1])*.5,(e[:,0]-e[:,1])*.5])
        rmse=np.sqrt((m*m).mean(axis=(1,2,3))*2*11/10)
        pred_err.append(abs(rmse-read(d/'pred.json')[group]['latin']['h14']['rmse']).max())
    errors.update(contrast=max(energy_err),forecastScore=max(pred_err))
    assert max(errors[k]for k in ['forecast','contrast','forecastScore'])<1e-7 and max(errors.values())<.01,errors
    write(d/'readback.json',serialize(errors))
    print(tag,errors)
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:verify(t)

