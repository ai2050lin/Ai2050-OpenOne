"""Shared offline contrasts. Row order [plant,form,focus] for each template."""
import os
from p4577_gpu import *
from threadpoolctl import threadpool_limits
import scipy.linalg as la
D77=HOME/os.getenv('P4577_STAGE','cross2')/'local'
A=HOME/'analysis'
ix=jsonread(D77.parent/'offline_plan.json')
bank=ix['design']['bank']
plants=bank['plants']
fam=np.array([x['family'] for x in plants])
gen=np.array([x['genus'] for x in plants])
gold=np.array([x['gold']for x in plants])
length=np.repeat([len(v)for x in plants for v in x['token']],2)
mask=np.arange(11)<length[:,None]
N=580
need(len(plants)==N and ix['design']['arms']==ARMS and ix['parent']==PRE,'stage')
splits=dict(old=np.arange(142),new=np.arange(142,580),all=np.arange(580))
def group_weights():
    u=np.unique(fam)
    mat=np.random.default_rng(4577).multinomial(len(u),np.full(len(u),1/len(u)),4000)
    return np.vstack([np.ones(len(fam)),mat[:,np.searchsorted(u,fam)]]).astype(float)
def boot(x,i,den=None):
    # Family clusters, all species/aliases in each sampled family kept together.
    u,inv=np.unique(fam[i],return_inverse=True)
    w=np.random.default_rng(4577).multinomial(len(u),np.full(len(u),1/len(u)),4000)
    w=np.vstack([np.ones(len(i)),w[:,inv]])
    m=x[i].reshape(len(i),-1)
    scale=w.sum(1,keepdims=True) if den is None else w@den[i].reshape(len(i),-1)
    return w@m/np.maximum(scale,1.e-20)
def ci(x):
    return np.stack([x[0],*np.quantile(x[1:],[.025,.975],axis=0)],-1).tolist()
def mean(a):return np.mean(a,axis=0)
def mse(x):return (x.astype('f8')**2).mean(-1)
def center11(x):return x-x.mean(-1,keepdims=True)
def readh(f):
    return (np.load(D77/f'h8_{f}.npy',mmap_mode='r').astype('u4')<<16).view('f4')
def ensure():
    check_write(HOME,512*2**20)
    A.mkdir(exist_ok=True,parents=True)
    check(D77.parent/'offline_plan.json',jsonread(D77/'index.json')['plan'])
    for key,h in ix['code'].items():check(Path(__file__).with_name(key),h)
def freeze():
    ensure()
    p=dict(phase=4577,parent=PRE,plan=sha(D77.parent/'offline_plan.json'),timestamp=clock(),
      added='Exploratory beyond primary GPU plan. Transfer from 142 held plants in old genera to 438 species in other genera. Estimate mean per-token template shift h8Short - h8Long on old group only per focus. Compare constant token shift, ordinal (fallback mean), fixed intersection kernel regression. Test predictions on new group without reading those test responses. Distinguish improved h8-E vs change prediction. Late forecast: regress signed KV rescue and total centered F-E from embedding sum, h8 name sum vs earlier and final name pieces and product kernel. Ridge1 train only on old group, same and opposite templates. Both forms pooled per family and stratified. No test interventions as features. Descriptive.',
      fields='For late forecast also compare h8 newline and final query vs h8 name alone. Compare all preceding, last, sum and product(earlier,last). No padding inputs. Signed KV additive law compared to K and V alone, position interaction closure and late closure.')
    need(not (A/'scope.json').exists(),'duplicate')
    save(A/'scope.json',p)
    print(clock(),D77)
if __name__=='__main__':freeze()
