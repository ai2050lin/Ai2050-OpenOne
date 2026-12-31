"""Recheck identities, all matched pairs, all activation boundaries, and primary metrics."""
from p4764_score import *
def check(k,stream=None):
    t=Run(k);d=t.d;doc=t.doc;ix=t.ix;f=t.scr;replay=read(d/'audit.json')
    for n,h in read(d/'done.json').items():assert sha(d/n)==h,n
    for n,h in read(R/'seal.json').items():assert sha(ROOT/n)==h,n
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    for attr in ('target','ctrl','model'):assert doc[attr]==read(lastR/f'{k}.json')[attr]
    oldAtlas=read(base/'p4763'/f'{k}.json')
    assert sorted(oldAtlas['groups'][oldAtlas['parent']['group']]['ids'])==sorted(t.names)
    assert sha(d/'natural.npz')==t.lock['sha']
    m=match(t.rows,doc,t.nat['ids'][:,0],t.p)
    assert all(m[key]==t.lock[key]for key in m)
    assert np.array_equal(f['ids'][:,0],f['ids'][:,1])
    assert np.array_equal(np.flatnonzero(t.orig!=t.nat['ids'][:,0]),replay['topChanges'])
    assert np.max(abs(f['lp'][:,0]-f['lp'][:,1]))<1e-4
    err=0;deltas={}
    for j,v in doc['target'].items():
        r=dict(np.load(d/f'B{j}.npz'))
        g=r['gate'].astype(float);g=g/(1+np.exp(-g));z=g*r['up'];a=r['applied']
        err=max(err,float(np.max(abs(r['z']-z))))
        np.testing.assert_allclose(r['z'],z,atol=1e-4,rtol=1e-4)
        assert not a[ix('off')].any()
        np.testing.assert_array_equal(a[0],r['z'][0])
        if t.q:
            for n in ['up','gate','headUp','mlpUp']:
                val=g[0]*r['up'][ix(n)] if n=='gate' else g[ix(n)]*r['up'][0]
                np.testing.assert_allclose(a[ix(n)],val,atol=1e-4,rtol=1e-4)
            ctrl=r['ctrlGate'][ix('ctrlUp')].astype(float)
            np.testing.assert_allclose(r['ctrlApplied'][ix('ctrlUp')],ctrl/(1+np.exp(-ctrl))*r['ctrlUp'][0],atol=1e-4,rtol=1e-4)
            assert np.array_equal(a[ix('restore')],a[0])
            for name,orig in [('up','both'),('gate','both'),('ctrlUp','both'),('headUp','heads'),('mlpUp','mlps')]:
                deltas[name]=max(float(abs(r[b][ix(name)]-r[b][ix(orig)]).max()) for b in ('gate','up'))
                assert deltas[name]<.002
            for h in range(3):
                expected=r['z'][ix('u'+str(h))].copy();expected[:,h]=0
                assert np.array_equal(a[ix('u'+str(h))],expected)
        else:
            b='early'if int(j)<(37 if k=='glm'else 31)else'late';assert not a[ix(b)].any()
    for i,r in enumerate(t.rows):
        assert t.tk.encode(r['text']).ids==doc['seq'][i]
        if r['answer']:
            ids=t.tk.encode(r['text']+' '+r['answer']).ids
            assert ids[:len(doc['seq'][i])]==doc['seq'][i]and ids[len(doc['seq'][i])]==t.ref[i]
        if stream is None:continue
        y=json.loads(next(stream));assert y['model']==k and y['row']==i and y['case']==r and y['seq']==doc['seq'][i]
        for j,b in enumerate(t.A):
            tid,w,*vals=y['arms'][b]
            assert tid==t.win[i,j]and t.token(tid)==w
            for x,name in zip(vals,['lp','ref','literal','entropy','kl'],strict=True):
                assert (x is None and np.isnan(f[name][i,j]))or x==f[name][i,j]
    rep=read(R/f'{k}_report.json');summary={}
    for label,uv in t.validPairs.items():
        a,b=uv.T
        assert len(set(t.ids[a]))==len(a) and (t.ids[a]==t.ids[b]).all()
        assert (t.orig[a]==t.orig[b]).all()
        for x,y in uv:
            i,j=doc['seq'][x],doc['seq'][y]
            assert len(i)==len(j) and i[-1]==j[-1] and abs(t.p[x]-t.p[y])<=.05
            if label in ('conflict','agree'):assert t.ref[x]==t.ref[y] and t.ref[x]>=0
            if label=='instruction':assert t.lit[x]==t.lit[y]and t.ref[x]==t.lit[x]
        summary[label]=len(a)
        assert len(a)==rep['pairs'][label]['n']
    a,b=t.validPairs[primary[k]].T
    if len(a):
        if t.q:
            measures=[('first','upGain',f['lp'][:,ix('up')].astype(float)-f['lp'][:,ix('both')]),('first','upVsGate',f['lp'][:,ix('up')].astype(float)-f['lp'][:,ix('gate')])]
        elif k=='glm':
            measures=[('mean','entropy',f['entropy'][:,2]-f['entropy'][:,0]),('mean','accGain',(t.win[:,2]==t.ref).astype(float)-(t.win[:,0]==t.ref))]
        else:measures=[('difference','literalCtrl',f['literal'][:,2].astype(float)-f['literal'][:,3])]
        for how,label,x in measures:
            vals={'first':x[a],'mean':(x[a]+x[b])/2,'difference':x[a]-x[b]}[how].astype(float)
            means=np.array([vals[t.blocks[a]==g].mean()for g in sorted(set(t.blocks[a]))])
            n=len(means);z=np.random.default_rng(4764).multinomial(n,[1/n]*n,4000)@means/n
            np.testing.assert_allclose([means.mean(),*np.percentile(z,[2.5,97.5])],(rep['pairs'][primary[k]][how]['ci'] if how=='first' else rep['pairs'][primary[k]][how])[label],atol=1e-6)
    return dict(model=k,rows=N,branches=len(t.A),pairs=summary,delta=deltas,productError=err,replay=replay,fullCases=stream is not None)
if __name__=='__main__':
    if len(sys.argv)>1:print(check(sys.argv[1]))
    else:
        with (R/'case_results.jsonl').open(encoding='utf8')as o:
            x={k:check(k,o) for k in MODELS};assert not o.read()
        write(R/'audit.json',x)
        for k,v in x.items():print(k,v['pairs'],v['productError'])
