"""Exploratory reset diagnostic only. Never counts as input prediction."""
from p4582_stats import *
def run():
    start=time.monotonic()
    v=un(np.load(TEST/'v.npy'))
    actual=np.concatenate([v[:,0],v[:,0]-v[:,1]],1)
    base=np.load(PRED/'position.npy')
    def se(x):return agg(norm2((x-actual).reshape(-1,1024)).reshape(-1,2),id0,j>=0)
    d=se(base)
    head=np.load(FIT/'read24.npz')
    ret={};prior=se(np.load(PRED/'roll_conditional.npy'))
    for block in [10,12,14,16,18,20]:
        h=un(np.load(TEST/f's{2*(block-8)}.npy'))
        for step in range(2*(block-8),24):
            a=np.load(FIT/f'block{step}.npz')
            h+=a['bias']+model_features(h,j,a['mu'],a['P'],3)@a['conditional']
        y=base+model_features(h,j,head['mu'],head['P'],3)@head['coef']
        y[j==0,1024:]=0
        err=se(y)
        ret[block]={}
        for key,sel in [('all',keep),('novel',keep&novel)]:
            ret[block][key]=[[ratio(num[:,k],d[:,k],sel)for k in (0,1)]for num in (d-err,prior-err)]
        prior=err
        print(block,[round(x['value']*100,2)for x in ret[block]['all'][0]],round(time.monotonic()-start,1),flush=True)
    save(OUT/'reset.json',ret)
if __name__=='__main__':
    with threadpool_limits(limits=4):run()
