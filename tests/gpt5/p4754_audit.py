"""Cross-check response endpoints, dose matching, token layouts and fold isolation."""
from p4754_predict import *
def audit(k,handle):
    d=R/k;doc=read(R/(k+'.json'));rows=read(R/'rows.json')
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    assert doc['groups']==groups(k) and doc['arms']==ARMS
    assert read(d/'pred_lock.json')['sha']==sha(d/'pred.npy')
    assert (d/'pred_lock.json').stat().st_mtime_ns<(d/'output.npz').stat().st_mtime_ns
    f=dict(np.load(d/'output.npz'));b=dict(np.load(d/'base.npz'));z=dict(np.load(d/'dose.npz'))
    a=read(R/(k+'_score.json'));pred=np.load(d/'pred.npy')
    for pack in (f,b,z):assert all(np.isfinite(v).all()for v in pack.values())
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    assert len(rows)==len(doc['rows'])==3328
    for i,r in enumerate(rows):
        item=json.loads(next(handle))
        assert item['row']==i and item['model']==k and item['text']==r['text']
        ids=tok.encode(r['text']).ids
        assert ids==doc['rows'][i]['ids']
        if C<=i<N+256:
            v=doc['rows'][i];u=doc['rows'][i^1]
            assert len(v['R'])==len(v['I'])==1 and v['R']==u['I'] and v['I']==u['R']
            assert v['end']==doc['rows'][i^4]['end'] and abs(v['R'][0]-doc['rows'][i^4]['R'][0])==3
            assert sorted(ids)==sorted(u['ids'])
            e,idx=(f,i)if i<N else(b,i-N)
            assert np.array_equal(e['logits'][:,idx][:,[doc['words'].index(v)for v in r['candidates']]],item['scores'])
    both=it=who=qual=0
    for i in range(C,N,2):
        r=rows[i];opts=[doc['words'].index(w)for w in r['candidates']]
        t=r['identity']*2
        j=8*r['family']+(i-C)%8
        def double(y,l):
            return int(y[l,opts[t]]>y[l,opts[t+1]] and y[l+1,opts[t]]<y[l+1,opts[t+1]])
        p=double(f['logits'][0],i);q=double(b['logits'][0],j)
        both+=p;it+=q;qual+=p*(1-q)
    assert [both,it,qual]==[a['role'][key]for key in ['both','it','exclusive']]
    own=np.load(d/'natural.npy',mmap_mode='r')
    assert np.array_equal(own[np.arange(N)[:,None],z['ids']],z['own'])
    assert np.allclose(z['norm'][:2],z['norm'][2:],atol=1e-5,rtol=1e-4)
    np.testing.assert_allclose(f['kl'][:,:512].astype(float).mean(1),a['tests']['all']['kl'],atol=1.e-9)
    # Reconstruct all held-family predictions with that fold's labels replaced by zeros.
    err=[]
    for j,h in enumerate([0,8,14]):
        x=np.load(d/f'h{h}.npy',mmap_mode='r')
        assert np.isfinite(x).all()
        for ix in range(4):
            for fold in range(2):
                sel=np.arange(C,N);labels=z['own'][C:].copy()
                in_layout=((sel-C)%8//4==ix//2)&(((sel%4//2)^(sel%2))==ix%2)
                hold=(sel-C)//16%2==fold
                te=sel[in_layout&hold];tr=sel[in_layout&~hold]
                labels[hold]=0
                y=forecast(x[:,tr],labels[tr-C].astype(float),x[:,te])
                err.append(float(abs(y-pred[1+j,te]).max()))
        for q in range(4):
            tr=np.arange(q,512,4);priorX=np.load(prev/k/f'h{h}.npy',mmap_mode='r')
            priorZ=np.load(prev/k/'natural.npy',mmap_mode='r')
            y=forecast(priorX[:,tr],priorZ[tr][:,z['ids'][q]].astype(float),x[:3,tr])
            err.append(float(abs(y-pred[1+j,tr]).max()))
    assert max(err)<.0001,err
    future=[]
    for j in read(d/'audit.json')['points']:
        x=np.load(d/f'h{j}.npy',mmap_mode='r')
        future.append(float(abs(x[0,C:N].reshape(64,8,-1)-x[0,C:N:8,None]).max()))
    peak=read(d/'audit.json')['peak']
    assert peak<.03 and max(future)<.001
    return dict(both=both,it=it,qualified=qual,noFuture=max(future),peak=peak,predError=max(err),restored=int((f['tokens'][0,:,0]==f['tokens'][12,:,0]).sum()))
if __name__=='__main__':
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    with (R/'case_results.jsonl').open(encoding='utf8')as handle:
        results={k:audit(k,handle)for k in MODELS}
        assert not handle.readline()
    write(R/'audit.json',results);print(results)
