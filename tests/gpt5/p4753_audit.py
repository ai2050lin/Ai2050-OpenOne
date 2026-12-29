from p4753_panel import *
def verify(k,handle):
    d=R/k;doc=read(R/(k+'.json'));rows=read(R/'rows.json')
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    for name,h in read(d/'done.json').items():assert sha(d/name)==h,name
    assert groups(k)==doc['groups']
    assert len(rows)==len(doc['rows'])==3584
    t=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    patch=dict(np.load(d/'patch.npz'));ev=dict(np.load(d/'output.npz'));b=dict(np.load(d/'base.npz'))
    for f in [ev,b,patch]:
        assert all(np.isfinite(f[kk]).all()for kk in f)
    assert max(abs(patch['dx'][[0,1]]-patch['dx'][[3,4]]).ravel()/(1+patch['dx'][[0,1]].ravel()))<1.e-4
    res=read(R/(k+'_effects.json'))
    for i,row in enumerate(rows):
        r=json.loads(next(handle))
        assert r['model']==k and r['prompt']==row['text']and r['row']==i
        ids=t.encode(row['text']).ids
        assert doc['rows'][i]['ids']==ids
        if i<N:
            a,c=[rows[patch[m][i]]for m in ('donor','wrong')]
            assert row['w']==a['w']==c['w'] and row['f']!=a['f']==c['f']
            if i<C:assert row['task']==a['task']!=c['task']
            else:assert row['target']==a['target']!=c['target'] and row['front']==a['front']==c['front']
        if row['task']==4:
            f,j=(ev,i)if i<N else(b,i-N)
            x,y=[doc['words'].index(v) for v in row['candidates'][::1-2*row['target']]]
            assert np.array_equal(np.asarray(r['margin']),f['logits'][:,j,x].astype(float)-f['logits'][:,j,y])
    for i,key in enumerate(tasks[:4]):
        np.testing.assert_allclose(ev['kl'][:,i:C:4].astype(float).mean(1),res['kl'][key]['kl'],atol=1.e-10)
    ok=[]
    for a in [C,1536,2048,2560,3072]:
        both=0
        for i in range(a,a+384,2):
            f,j=(ev,i)if i<N else(b,i-N)
            x,y=[doc['words'].index(v)for v in rows[i]['candidates']]
            both+=int(f['logits'][0,j,x]>f['logits'][0,j,y]and f['logits'][0,j+1,y]>f['logits'][0,j+1,x])
        ok.append(both)
    assert ok==res['new']['both']
    peak=read(d/'audit.json')['peak'];assert peak<.03
    errors=[]
    for j in read(d/'audit.json')['points']:
        x=np.load(d/f'h{j}.npy',mmap_mode='r');assert np.isfinite(x).all()
        errors.extend(float(np.max(abs(x[0,:C:4]-x[0,i:C:4]))) for i in [1,2,3])
        errors.append(float(np.max(abs(x[0,C::4]-x[0,C+1::4]))))
    assert max(errors)<.001,errors
    for name in ['route','natural','routed']:
        x=np.load(d/(name+'.npy'),mmap_mode='r');assert np.isfinite(x).all()
    route=np.load(d/'route.npy')
    assert route.shape==(N,doc['model']['heads'],8)and route[:,:,:3].sum(-1).max()<1.0001
    return dict(peak=peak,noFuture=max(errors),restored=int((ev['tokens'][0,:,0]==ev['tokens'][14,:,0]).sum()),both=ok)
if __name__=='__main__':
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    with (R/'case_results.jsonl').open(encoding='utf8') as handle:
        data={k:verify(k,handle)for k in MODELS}
        assert not handle.readline()
    print(data);write(R/'audit.json',data)
