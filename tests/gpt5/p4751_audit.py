from p4751_score import *
def verify(k):
    doc=read(R/(k+'.json'));d=R/k
    s=read(R/(k+'_scores.json'))
    for file,h in read(d/'done.json').items():assert sha(d/file)==h,file
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    out={}
    for part,arms in [('train',5),('test',19)]:
        rows=doc[part];n=len(rows)
        audit=read(d/(part+'Audit.json'));assert max(audit.values())<.01
        if part=='test':assert max(audit[q]for q in ['mass','alpha','value','equalNorm'])<.001
        assert all(tok.encode(r['text']).ids==r['ids']for r in rows)
        data=np.load(d/(part+'.npz'));assert all(np.isfinite(data[key]).all()for key in data.files)
        y=data['logits'].reshape(2,arms,n,15).astype(float)
        trace=np.load(d/(part+'Trace.npz'))
        for i,j in enumerate(doc['probe']):assert abs(y[i]-trace[str(j)+'_'+str(doc['model']['blocks']-1)]).max()<.01
        a=np.load(d/(part+'A.npy'),mmap_mode='r')
        v=np.load(d/(part+'V.npy'),mmap_mode='r')
        assert v.shape[-1]==128
        if part=='train':
            prev_y=np.load(old50/k/'train.npz')['logits'].reshape(2,5,n,15)
            out['earlier']=float(abs(prev_y[:,:4]-y[:,:4]).max())
            assert out['earlier']<.01
            old=np.load(old50/k/'trainMark.npz')
            assert abs(old['a']-a).max()<.001 and abs(old['v']-v[...,::32]).max()<.001
            continue
        out['nativeJoint']=float(abs(y[:,0]-y[:,11]).max())
        out['peerJoint']=float(abs(y[:,3]-y[:,9]).max())
        assert max(out.values())<.01
        i,j=np.triu_indices(11,1);g=y[...,i]-y[...,j]
        zz=g[:,3:10]-g[:,1:2]-g[:,2:3]+g[:,0:1]
        direct=(zz**2).mean((0,2,3))
        np.testing.assert_allclose(direct,s['sets']['all']['I'],atol=1e-10)
        power=np.load(d/(part+'Power.npy'));perms=np.load(d/(part+'Perm.npy'))
        maxerr=0.;ref=[];null=[]
        for ix,r in enumerate(rows):
            loc=np.array(r['N']);L=len(loc)
            h=a[ix,:,:,:L].astype(float)
            w=np.repeat(v[ix,:,:,:L].astype(float),h.shape[1]//v.shape[2],1)
            z=np.einsum('lhp,lhpu->lhu',h,w)
            ref.append(z)
            c=h-h.mean(2,keepdims=True);b=w-w.mean(2,keepdims=True)
            null.append(((c*c).sum(2)*(b*b).sum((2,3))).sum(1)/(L-1))
            rs=[z,h.sum(2)[:,:,None]*w.mean(2),np.einsum('lhp,lhpu->lhu',c,b)]
            for t in range(3):
                ids=perms[ix,t][loc]-loc[0]
                assert sorted(ids.tolist())==list(range(L))
                if t==1:assert ids[-1]==L-1
                if t==2:assert ids[0]==0
                rs.append(np.einsum('lhp,lhpu->lhu',c,b[:,:,ids,:]))
            a1=(np.stack(rs,1)**2).sum((2,3))
            maxerr=max(maxerr,float(np.max(abs(a1-power[:,:,ix])/(1+a1))))
        out['maxNormError']=maxerr;assert maxerr<.001
        out['actualNullRatio']=float(power[:,2].mean(dtype=float)/np.mean(null))
        np.testing.assert_allclose(out['actualNullRatio'],s['sets']['all']['lift'][0],rtol=1e-6)
        f=np.load(d/'forecast_j.npz')
        err=np.square(f['slotsAll']-np.array(ref)).mean()
        np.testing.assert_allclose(err,s['forecast']['j']['mean']['slotsAll'],rtol=2e-5)
        out['jointRisk']=err
        hits=y[...,:11].argmax(3)==np.array([r['gold']for r in rows])
        assert (hits[:,:1]&~hits).sum((0,2)).tolist()==s['sets']['all']['loss']
    return out
if __name__=='__main__':
    res={k:verify(k)for k in sys.argv[1:]or MODELS}
    if len(res)==3:write(R/'audit.json',res)
    print(res)
