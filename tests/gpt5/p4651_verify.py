"""CPU-only alternative consistency and identity checks including controls."""
from p4651_panel import *
import numpy as np
def verify():
    logs={}; end=''
    for tag in ['q1','g1','q2','g2']:
        d=L/tag;pl=read(d/'plan.json')
        start=pl['start'];assert start>end
        for k,h in read(d/'done.json').items():assert sha(d/k)==h
        lines=(d/'progress.log').read_text('utf8').splitlines()
        elapsed=[float(v.split('elapsed=')[1].split('s')[0]) for v in lines]
        end=lines[-1][:19]
        assert 'complete' in lines[-1]and max(np.diff(elapsed))<300
        logs[tag]=dict(start=start,finish=end,elapsed=elapsed[-1],peak=max(float(v.split('peak=')[1].split()[0])for v in lines),shared=max(float(v.split('shared=')[1].split()[0])for v in lines))
        if tag.endswith('2'):
            c=read(d/'control.json')
            assert c['source']==sha(Path(__file__).with_name('p4651_control.py'))and c['protocol']==sha(L/'source-control.md')
            z=np.load(d/'control.npz')
            assert np.max(abs(z['scores'][0]-np.load(L/(tag[0]+'1')/'plantscores.npz')['scores'][3]))<.002
            assert abs(z['norms'][0]-z['norms'][[2,4]]).max()<1e-5
            continue
        for stem in ['plant','part']:
            w=np.load(d/(stem+'steps.npz'));scores=np.load(d/(stem+'scores.npz'))['scores'].astype(float)
            report=read(L/(tag+'_'+stem+'.json'))
            sel=w['targets'][None,:,None,None]==np.arange(11)
            a=(sel*scores).sum(-1)-np.log((np.exp(scores)*(~sel)).sum(-1))
            for j,k in enumerate(w['names']):
                row=report['actions'][k]
                assert abs((a[j]-a[0]).mean(0)-row['delta']).max()<.000006
                assert ((scores[j].argmax(-1)==w['targets'][:,None]).sum(0)==row['win']).all()
                assert ((scores[j].argmax(-1)!=scores[0].argmax(-1)).sum(0)==row['change']).all()
    print(logs)
    assert sum(x['elapsed']for x in logs.values())<10800
    write(L/'execution.json',logs)
if __name__=='__main__':verify()
