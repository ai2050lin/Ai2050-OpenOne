from p4750_score import *
def check(k):
    d=R/k;doc=read(R/(k+'.json'));r=read(R/(k+'_scores.json'))
    for p,v in read(d/'done.json').items():assert sha(d/p)==v,p
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    assert read(d/'prediction.json')['train']==sha(d/'train.npz')
    assert read(d/'prediction.json')['digest']==sha(d/'forecast.npz')
    tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    for part in ['train','test','color','season']:
        for v in doc[part]:assert tk.encode(v['text']).ids==v['ids']
    out={}
    for part,arms in [('train',5),('test',12)]:
        assert max(read(d/(part+'Audit.json')).values())<.01
        n=len(doc[part]);total=n+(0 if part=='train'else 2*len(doc['color']))
        data=np.load(d/(part+'.npz'))
        assert all(np.isfinite(data[key]).all()for key in data.files)
        y=data['logits'].reshape(2,arms,total,15)
        old=np.load(past/k/(part+'.npz'))['logits'][0,-n:]
        out[part+'Past']=float(abs(y[:,0,:n,:11]-old).max())
        assert out[part+'Past']<.01
        trace=np.load(d/(part+'Trace.npz'))
        for j,site in enumerate(doc['probe']):
            tag=str(site)+'_'+str(doc['model']['blocks']-1)
            assert abs(trace[tag]-y[j]).max()<.01
        if part=='test':
            a,b=np.triu_indices(11,1)
            v=y[:,:,:n,:11].astype(float)
            gaps=v[...,a]-v[...,b]
            energy=[]
            for u,w,z in [(1,2,3),(1,2,4),(9,10,11)]:
                energy.append(float(np.mean(((gaps[:,z]-gaps[:,u])-(gaps[:,w]-gaps[:,0]))**2)))
            out['energy']=energy
            np.testing.assert_allclose(energy,r['interaction']['E'],atol=1e-10)
            f=np.load(d/'forecast.npz');mark=np.load(d/'testMark.npz')
            v=mark['v'][:n];alpha=mark['a'][:n];heads=alpha.shape[2]//v.shape[2]
            product=np.sum(alpha[...,None]*v.repeat(heads,axis=2),axis=3)
            risk=np.mean((product.astype(float)-f['joint_j'])**2)
            out['jointRisk']=risk
            np.testing.assert_allclose(risk,r['forecast']['j']['risk']['joint'],rtol=1e-5)
            # Saved outputs for all three projected readouts and full head contrasts
            for letter in ('a','v','j','out'):assert np.isfinite(f['joint_'+letter]).all()
            for name,begin,end,shift in [('test',0,n,0),('color',n,n+len(doc['color']),0),('season',n+len(doc['color']),total,11)]:
                sub=y[:,:,begin:end,shift:15 if shift else 11].argmax(-1)+shift
                hit=sub==np.array([v['gold']for v in doc[name]])
                for group,idx in [('all',np.arange(end-begin)),('strict',r[name]['strictRows'])]:
                    if len(idx):
                        vals=hit[:,:,idx];fail=vals[:,0]&~vals[:,3]
                        assert (vals&fail[:,None]).sum((0,2)).tolist()==r[name][group]['rescues']
    return out
if __name__=='__main__':
    values={k:check(k)for k in (sys.argv[1:]or MODELS)}
    print(values)
    if len(values)==3:write(R/'audit.json',values)
