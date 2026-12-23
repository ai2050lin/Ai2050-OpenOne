"""Post-hoc missingness sensitivity. Preserve the original score table and compare all other cases."""
import p4565_predict as primary
from p4565_base import *
def run():
    d=D/'sensitivity'
    d.mkdir()
    check_write(d,64*2**20)
    config=dict(start=clock(),exploratory=True,code=sha(Path(__file__)),original=sha(D/'predict/index.json'),
        reason='The FIOB alias is a single token. A zero-to-zero cosine dissimilarity was returned as one for a missing source, with a disastrous held-out shift. Never use this as a valid similarity. Keep all subjects. Impute the within-pair contrast by the no-change default when both inputs are zero. This preserves norm=0 and does not estimate their similarity. Entire prediction exercise is exploratory.')
    save(d/'revision.json',config)
    base=primary.stats
    def support(x):
        ans=base(x)
        y=x.reshape(334,2,2,-1)
        mask=~np.any(y,axis=(2,3))
        ans[:,1::3][mask]=0
        return ans
    primary.stats=support
    primary.D=d
    try:primary.paths()
    finally:primary.D=D;primary.stats=base
    def read(p):
        with p.open(encoding='utf8')as f:return list(csv.DictReader(f))
    old=read(D/'predict/held.csv');new=read(d/'predict/held.csv')
    need([(r['code'],r['fold'],r['target'],r['truth'])for r in new]==[(r['code'],r['fold'],r['target'],r['truth'])for r in old],'same test set')
    need([r for r in old if r['target']=='dose']==[r for r in new if r['target']=='dose'],'unaffected dose')
    save(d/'index.json',dict(end=clock(),revision=sha(d/'revision.json'),result=sha(d/'predict/index.json')))
if __name__=='__main__':run()
