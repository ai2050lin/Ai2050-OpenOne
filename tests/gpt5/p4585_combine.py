"""Retain incorrect exploratory outputs, compare every original kernel, and substitute only changed arms."""
from p4585_base import *
import p4585_measure as me, p4585_step as st, p4585_sources as so, p4585_early as ee, p4585_forecast as ff
GR=R85/'grad2/local'
for mod in (me,st,so,ee,ff):mod.GR=GR
def compare():
    old=verify85('grad1');new=verify85('grad2')
    orig=np.load(old/'kernel.npz');correct=np.load(new/'kernel.npz')
    diff={k:float(abs(orig[k]-correct[k]).max()) for k in orig.files}
    print({k:v for k,v in diff.items() if v})
    support=['B%dD'%i for i in (3,7,11,15,19)]
    need(set(k for k,v in diff.items() if v)==set(support),'alias scope')
    for key in ['B0O','B13D','embedding']:
        x,y=[t.load(f/(key+'.pt'),weights_only=True,map_location='cpu') for f in [old,new]]
        need(all(t.equal(x[i],y[i]) for i in (x.keys() if type(x)==dict else range(len(x)))),'identical')
    need(np.array_equal(np.load(old/'scores.npy'),np.load(new/'scores.npy')),'scores')
    save(R85/'differences.json',diff)
    place=R85/'superseded'
    place.mkdir(exist_ok=True)
    for f in 'kernel.csv reuse.json sources.json projection.json single.json early_score.json early.npz early.json'.split():
        if not (place/f).exists():
            src=(R85/f).resolve(strict=True);need(src.parent==R85.resolve(),'scope')
            src.rename(place/f)
    me.inspect_grad();so.spans();ee.predict()
def combine():
    first,second=[np.load(verify85(tag)/'scores.npz') for tag in ('step1','step3')]
    need(np.max(abs(first['base']-second['base']))<.0001,'baseline')
    out=R85/'combined';out.mkdir(exist_ok=True)
    np.savez(out/'scores.npz',**{k:(second if k=='B19D' else first)[k] for k in first.files})
    me.verify85=ff.verify85=lambda tag:out
    me.steps('combined');ff.report()
if __name__=='__main__':
    if sys.argv[-1]=='compare':compare()
    else:combine()
