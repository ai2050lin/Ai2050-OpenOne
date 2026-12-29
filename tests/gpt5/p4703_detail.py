"""Measured two-by-two perturbation source and receiver. Log decomposition is descriptive."""
from p4703_score import *
def analyze(tag):
    root=R/tag[0]
    a=dict(np.load(root/'arms.npz'))
    rows=read(R/f'{tag}.json')['rows']
    j=np.flatnonzero([r['chosen'] for r in rows[::2]])
    v={k:center(z.astype(float)-a['baseReplay']) for k,z in a.items()if k!='base'}
    v['target']=center(a['base'][1::2].astype(float)-a['baseReplay'])
    e={k:sq(z)for k,z in v.items()}
    A=total(e['indirect'][j]);B=total(e['opposite'][j^1]);C=total(e['opposite'][j]);D=total(e['indirect'][j^1])
    dest=np.sqrt(B/A*D/C)
    src=np.sqrt(C/A*D/B)
    assert np.allclose(dest*src,D/A)
    results=dict(relative=dict(onOn=ci(A/A),onOff=ci(B/A),offOn=ci(C/A),offOff=ci(D/A)),
           receiver=ci(dest),source=ci(src),balance=ci(np.log(dest/src)),crossFactor=ci(A*D/(B*C)))
    for label,i in [('on',j),('off',j^1)]:
        def par(x):
            return ratio(dot(v['indirect'][i],v[x][i]),np.sqrt(e['indirect'][i]*e[x][i]))
        val={k:par(k)for k in ('direct','target','opposite','wrong','naturalSix')}
        for other in ('direct','indirect','wrongJoint'):
            d=sq(v['target'][i]).reshape(N,-1).sum(1)
            a0=sq(v['target'][i]-v[other][i]).reshape(N,-1).sum(1)
            a1=sq(v['target'][i]-v['joint'][i]).reshape(N,-1).sum(1)
            r=a0-a1
            leave=(r.sum()-r)/(d.sum()-d)
            val[other+'_robust']={'positive':int((r>0).sum()),'loo':[float(leave.min()),float(leave.max())]}
        results[label]=val
    write(R/f'{tag}_detail.json',results)
    print(tag,'receiver, source, interaction',np.round([results[k]for k in ('receiver','source','crossFactor')],4))
    print('gains per group',results['on']['direct_robust'],results['on']['indirect_robust'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:analyze(tag)
