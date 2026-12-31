"""Recheck natural residual, signs, discovery, branch feedthrough and row summaries without CUDA."""
from p4776_stats import *
def verify(h,ledger=None):
    p=np.load(M/f'part{h}.npz');L=read(M/'lock.json');j=L['arms'].index
    r=rows[h:h+384];t=p['hs14'].copy();errors=0.
    for l in range(14,21):
        q=str(l)
        for branch in p[q+'natural']:t+=branch
        for k in ['H','M']:
            x=p[q+k+'effects'];y=p[q+k+'pair']
            assert np.allclose(x[[i for i in range(16)if i.bit_count()%2]].sum(0)*4,y[:3],atol=.001,rtol=.001)
            idx,peer=L[q][k];assert not set(idx)&set(peer)
            if not h:
                assert np.array_equal(np.argsort(-p[q+k+'cross'])[:len(idx)],idx)
            else:
                u,v,s=p[q+k+'amp'].T
                assert np.allclose(u,v*s,rtol=.001,atol=.001)
        if h:
            z=p[q+'G'];w=p[q+'U'];err=abs(z/(1+np.exp(-z))*w-p[q+'M']).max()
            assert err<.002;errors=max(errors,float(err))
    assert abs(t-p['hs21']).max()<.001
    if not h:return
    top=p['ids'];values=p['logits'];opt=p['option']
    assert np.isfinite(opt).all()and np.isfinite(values).all()
    for k in ['clean','noop','restoreHM']:
        assert np.array_equal(top[:,j(k),0],p['orig_ids'][:,0]) and abs(opt[:,j(k)]-p['orig_option']).max()<.03
    for c,tok in enumerate(tokens):
        i,v=np.nonzero(top[:,:,0]==tok)
        assert np.allclose(values[i,v,0],opt[i,v,c],atol=.0001)
    x=p['gate'];u=p['up'];assert abs(x/(1+np.exp(-x))*u-p['z']).max()<.002
    # Independent contrasts from literal labels and activation values.
    for k in ['14','18','20']:
        b=p[k+'M'].reshape(8,8,3,2,8)
        ids=L[k]['M'][0];eff=p[k+'Meffects'][:,:,ids]
        a=b[:,:,:,0]-b[:,:,:,1];sq=(a**2).mean((0,1));c=p[k+'Mpair'][:3,ids]/np.maximum(sq,1e-20)
        cross=(a[:,:,0]*a[:,:,1]).mean((0,1))*c[0]
        assert np.allclose(cross,p[k+'Mcross'][ids],rtol=.003,atol=.001)
        for m,feature in enumerate(['pos','label','role','target']):
            s=np.array([1-2*v[feature]for v in r]).reshape(8,8,3,2,1)
            y=(((b*s).mean((1,3)))**2).mean(0)*c
            assert np.allclose(y,eff[1<<m],rtol=.003,atol=.001)
    if ledger:
        for i,q in enumerate(ledger[h:h+384]):
            assert q['winners']==top[i,:,0].tolist()
            other=1 if q['slot']%2==0 else 2
            assert np.allclose(q['margins'],(opt[i,:,0]-opt[i,:,other])*(1-2*q['target']))
    return [float(p['errorclean']),errors,float(abs(t-p['hs21']).max())]
def audit():
    for k,h in read(M/'done.json').items():assert sha(M/k)==h
    assert sha(M/'part0.npz')==read(M/'lock.json')['sha']
    ledger=[json.loads(v)for v in (R/'case_results.jsonl').read_text('utf8').splitlines()]
    assert len(ledger)==len(set(x['text']for x in ledger))==2688
    verify(0);v=np.array([verify(h,ledger)for h in range(384,len(rows),384)])
    results=read(R/'conclusion.json')
    for f,part in results['results'].items():
        ii=[r for r in ledger[384:]if r['mode']==f]
        assert len(ii)==768
        hit=np.array([r['correct'] for r in ii]);m=np.array([r['margins']for r in ii])
        for k,name in enumerate(results['arms']):
            o=part['arms'][name]
            assert hit[:,k].sum()==o['hit']and (hit[::2,k]&hit[1::2,k]).sum()==o['both']
            assert abs((m[:,0]-m[:,k]).mean()-o['loss'][0])<1.e-5
    print('replay, product, closure',v.max(0))
if __name__=='__main__':audit()
