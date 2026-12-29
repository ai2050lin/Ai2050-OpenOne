"""Exploratory after the main Qwen test: who supplies pair-specific effects?"""
from p4714_score import *
from p4714_disjoint import L
def receiver(base,tag):
    y=dict(np.load(base/tag[0]/'test.npz'))
    out={}
    true=centered(y['000'])-centered(y['mid'])
    for label,r in [('peerInReceiver',centered(y['peer'])-centered(y['mid'])),
                    ('randomInReceiver',centered(y['noise'])-centered(y['mid'])),
                    ('donorOwnResponse',true[np.arange(len(true))^8]),
                    ('donorFull',-.5*effects(y)['full'][np.arange(len(true))^8]),
                    ('ownFull',-.5*effects(y)['full'])]:
        def block(x):return x.reshape(NT,-1)
        err=block(true-r)
        a,b=block(true),block(r)
        A=var(a,2);B=var(b,2);C=var(err,2)
        out[label]=dict(centeredR=ci(1-C/A),cos=ci(.5*(A+B-C)/np.sqrt(A*B)),
                        centeredFraction=ci(A/en(true,2)),rawR=keep(r,true,2))
    assert np.allclose(out['peerInReceiver']['rawR'],read(base/f'{tag}_summary.json')['causal']['all']['peer'])
    write(base/f'{tag}_receiver.json',out)
    print(base.name,tag,'R',[(k,round(v['centeredR'][0],3))for k,v in out.items()])
if __name__=='__main__':
    check_write(R,1<<28)
    for base in [R,L]:
        for tag in MODELS:
            if (base/f'{tag}_summary.json').exists():receiver(base,tag)
