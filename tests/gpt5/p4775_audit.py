"""Recompute pairing, discovery lock, single-head mechanics, visibility and primary statistics offline."""
from p4775_stats import *
def check(start,record=False):
    with np.load(M/f'part{start}.npz') as p:
        i=np.arange(384);y=p['orig_option'];ix=np.arange(start,start+384)
        r=rows[start:start+384];seq=d['seq'][start:start+384]
        for k,s in enumerate(seq):
            key=k//48*48+(k%48+24)%48
            assert len(s)==len(seq[key])and s[-1]==25 and r[key]['answer']!=r[k]['answer']
            assert s[:-4]==seq[k^1][:-4] and s[-3:]==seq[k^1][-3:]
            if k%12<8:
                c=k//12*12+[6,7,4,5,2,3,0,1][k%12]
                assert s[:-4]==seq[c][:-4] and s[-3:]==seq[c][-3:] and r[c]['answer']==r[k]['answer']
        for l in ['21','28']:
            v=p[l+'mass'];assert np.max(abs(v.sum(-1)-1))<1.e-4
        z=p['trace'].sum(1);u=z[:,3:];g=z[:,:3]
        err=float(abs(g/(1+np.exp(-g))*u-p['naturalZ']).max());assert err<.001
        if start<768:return dict(trace=err)
        ids=p['ids'];log=p['logits'];opt=p['option'];up=p['up'];gate=p['gate'];act=p['z']
        assert np.max(abs(gate/(1+np.exp(-gate))*up-act))<.001
        assert np.max(abs(gate[0]-g))<.001 and np.max(abs(up[0]-u))<.001
        j=read(M/'lock.json')['arms'].index
        assert np.array_equal(ids[:,0,0],p['orig_ids'][:,0]) and np.array_equal(ids[:,0],ids[:,1])
        assert np.allclose(opt[:,0],opt[:,1],atol=.0001)
        assert abs(opt[:,j('both')]-opt[i^1,0]).max()<.03
        assert np.array_equal(ids[:,j('both'),0],ids[i^1,0,0])
        assert (log[:,:,:-1]>=log[:,:,1:]).all() and np.isfinite(opt).all()
        for k,tok in enumerate(tokens):
            q,h=np.nonzero(ids[:,:,0]==tok)
            assert np.allclose(log[q,h,0],opt[q,h,k],atol=.0001)
        e=p['edge']
        assert abs(e[0]-p['28branches'][:,0]).max()<.002
        if record:
            ledger=[json.loads(z) for z in (R/'case_results.jsonl').read_text('utf8').splitlines()[start:start+384]]
            assert np.array_equal(ids[:,:,0],[r['winners'] for r in ledger])
            for k,v in enumerate(ledger):
                col=3 if v['family']=='country' else 4
                assert np.allclose((opt[k,:,2]-opt[k,:,col])*(1 if v['answer']=='music' else -1),v['margins'])
        return dict(trace=err,opposite=float(p['opposite']),replay=float(p['drift']),matchedH0=float(abs(e[0]-p['28branches'][:,0]).max()))
def audit():
    for f,h in read(M/'done.json').items():assert sha(M/f)==h,f
    L=read(M/'lock.json')
    for f,h in zip([0,384],L['discovery']):assert sha(M/f'part{f}.npz')==h
    idx=np.arange(768);idx=idx[idx%12<8]
    v=np.concatenate([np.load(M/f'part{i}.npz')['21mass']for i in [0,384]])[idx]
    q=(v[::2,:,2]-v[::2,:,3]+v[1::2,:,3]-v[1::2,:,2]).mean(0)/2
    assert np.max(abs(q-L['strength']))<1.e-6 and int(q.argmax())==L['heads']['21'][0]
    metrics=[check(i,True)for i in range(0,len(rows),384)]
    out=read(R/'conclusion.json')
    tests=[json.loads(v)for v in (R/'case_results.jsonl').read_text('utf8').splitlines()]
    assert len(tests)==len(rows)
    for fam,part in out['results'].items():
        for key,result in part.items():
            t=[v for v in tests if v['family']==fam and v['mode']==key]
            assert len(t)==384
            y=np.array([v['correct'] for v in t]);m=np.array([v['margins']for v in t])
            for op,b in result['arms'].items():
                k=L['arms'].index(op)
                assert b['both']==int((y[::2,k]&y[1::2,k]).sum())
                assert b['hits']==int(y[:,k].sum()) and abs(b['loss'][0]-(m[:,0]-m[:,k]).mean())<.0001
    print('checked',len(rows),'max errors',{k:max(z.get(k,0)for z in metrics)for k in metrics[-1]})
if __name__=='__main__':audit()
