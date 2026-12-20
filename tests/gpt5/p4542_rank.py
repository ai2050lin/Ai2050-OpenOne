"""Freeze and check candidates chosen from discovery on old native material."""
from p4542_base import *
from p4542_discover import SPEC
def choice(n):
    pairs,fam,g=split()
    y=np.load(D/n/'local/head.npz')
    require(np.array_equal(y['ids'],pairs.ravel()),'order')
    out={};rank=[]
    for key in ['effect','stim','energy']:
        B=y[key].reshape(-1,2,8,40).mean(1).astype(float)
        out[key]=np.stack([B[g==grp].mean(0)for grp in np.unique(g)]).mean(0)
    rng=np.random.default_rng(SEED)
    def pick(x):return np.argsort(-x,kind='stable')[:2].tolist()
    winner=np.unravel_index(out['effect'].argmax(),(8,40))
    p=dict(best=[int(winner[0]+4),int(winner[1])],selection={})
    for a in range(8):
        sel=pick(out['effect'][a]);amp=pick(out['stim'][a])
        rand=rng.choice(np.delete(np.arange(40),sel),size=2,replace=False).tolist()
        p['selection'][str(a+4)]=dict(candidate=sel,amplitude=amp,random=rand)
        for h in range(40):rank.append(dict(layer=a+4,head=h,selected=h in sel,random=h in rand,amplitude=h in amp,**{k:v[a,h]for k,v in out.items()}))
    return p,rank
def run(d,store):
    cfg,rows=choice(sys.argv[1]);check41(d,'ranking.csv',rows,store)
    if store:save(d/'fixed.json',cfg)
    else:require(read(d/'fixed.json')==cfg,'freeze')
    print(cfg,flush=True)
if __name__=='__main__':
    calc(protocol('rank',SPEC,['discover','rank'],[sys.argv[1]]),run)
