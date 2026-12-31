"""Read-back: artifact chain, locked identity, actual applied z, held-out contrasts."""
from p4763_score import *
def check(k,stream=None):
    d,doc,rows,fit,u=getset(k)
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    assert sha(R/'seal.json')==read(d/'plan.json')['seal']
    reg=read(base/'p4762'/f'{k}.json')
    def member(region):
        return sorted([f'B{j}/U{a}'for j,m in doc[region].items() for a in m])
    q=k=='qwen';group='P4732.trio' if q else 'P4762.C01'
    assert member('target')==sorted(reg['groups'][group]['ids'])
    assert member('ctrl')==sorted(reg['groups']['P4762.trioMatched'if q else 'P4762.matched']['ids'])
    lock=read(d/'freeze.json')
    assert set(lock['fit']).isdisjoint(u)
    f=dict(np.load(d/'scores.npz'));orig=np.load(d/'natural.npz')['ids']
    assert np.array_equal(np.flatnonzero(f['ids'][:,0,0]!=orig[:,0]),read(d/'audit.json')['topChanges'])
    assert np.array_equal(f['ids'][:,0],f['ids'][:,1])
    np.testing.assert_allclose(f['lp'][:,0],f['lp'][:,1],atol=1e-4,rtol=0)
    I=doc['arms'].index;donor=np.load(d/'donor.npy')
    assert all(i!=j and rows[i]['split']==rows[j]['split'] and rows[i]['task']==rows[j]['task']for i,j in enumerate(donor))
    err=0
    for l,units in doc['target'].items():
        a=dict(np.load(d/f'B{l}.npz'))
        z=a['z'];gate=a['gate'].astype(float);v=a['up'].astype(float);g=gate/(1+np.exp(-gate))
        applied=a['applied']
        err=max(err,float(abs(g*v-z).max()))
        np.testing.assert_allclose(g*v,z,atol=1e-4,rtol=1e-4)
        assert np.array_equal(applied[0],z[0])and not applied[I('off')].any()
        assert np.array_equal(applied[I('restore')],z[0])
        for name,x in [('gate',g[0]*v[I('gate')]),('up',g[I('up')]*v[0]),('mean',np.broadcast_to(lock['zFit'][l],z[0].shape))]:
            np.testing.assert_allclose(applied[I(name)],x,atol=1e-4,rtol=1e-4)
        if q:
            for a0 in range(3):
                x=z[I('u'+str(a0))].copy();x[:,a0]=0
                assert np.array_equal(applied[I('u'+str(a0))],x)
    tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    for i,r in enumerate(rows):
        assert tk.encode(r['text'][k]).ids==doc['seq'][i]
        if i<3*F and i%3==0:
            assert doc['ref'][i]==doc['ref'][i+2] and doc['seq'][i]+[doc['ref'][i]]==doc['seq'][i+1]
        if stream is None:continue
        rec=json.loads(next(stream));assert rec['model']==k and rec['row']==i and rec['seq']==doc['seq'][i]
        for j,name in enumerate(doc['arms']):
            tid,w,lp,en,rp=rec['arms'][name]
            assert tid==f['ids'][i,j,0]and tk.decode([tid],skip_special_tokens=False)==w and lp==f['lp'][i,j]and en==f['entropy'][i,j]
            assert (rp is None and doc['ref'][i]<0)or rp==f['ref'][i,j]
    report=read(R/f'{k}_report.json')
    pr=np.load(R/f'{k}_forecast.npz');assert set(pr['hold'])==set(u)and set(pr['fit'])==set(fit)
    for task0 in tasks:
        p=report['panels'][task0];ss=np.array([i for i in u if rows[i]['task']==task0])
        assert len(ss)==p['n'] and p['arms']['off']['flips']==int(sum(f['ids'][ss,0,0]!=f['ids'][ss,I('off'),0]))
        m='both' if q else 'attn'
        for a,b,key in [('clean','off','off'),('ctrl','off','matched'),('restore',m,'rescue'),('restore','alt','rescueAdv'),('gate',m,'gateRescue'),('up',m,'upRescue')]:
            vals=f['lp'][ss,I(a)].astype(float)-f['lp'][ss,I(b)]
            if task0 in tasks[3:]:vals=vals.reshape(-1,4).mean(1)
            w=np.random.default_rng(4763).multinomial(len(vals),np.repeat(1/len(vals),len(vals)),4000)
            np.testing.assert_allclose([vals.mean(),*np.percentile((w@vals)/len(vals),[2.5,97.5])],p['ci'][key],atol=1e-6)
    return dict(productError=err,arms=len(doc['arms']),fit=len(fit),hold=len(u),rows=N,replay=read(d/'audit.json'),readback=stream is not None)
if __name__=='__main__':
    if len(sys.argv)>1:print(check(sys.argv[1]))
    else:
        with (R/'case_results.jsonl').open(encoding='utf8') as o:
            audit={k:check(k,o)for k in MODELS};assert not o.read()
        print(audit);write(R/'audit.json',audit)
