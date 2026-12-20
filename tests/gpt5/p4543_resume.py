"""Finish from the verified completed stages. Reserve only the remaining peak on top of actual disk occupancy."""
from p4543_base import *
@lru_cache(None)
def prev():
    # One new 16-way trajectory (~1.1 GiB), plus descriptors and results, no more full fields.
    check_write(D,3*2**30)
    require(sha(SRC/'final.json')==PREV,'P4542')
    ix=read(SRC/'final.json')
    for n,h in ix['code'].items():require(sha(HERE/n)==h,n)
    for k in ['chain','blocks','endpoint','rank','preference','direction','transfer']:
        require(prior.verify(k)==ix['success'][k],k)
    require(sha(DIR/'audit.json')==prior.PREV and sha(R/'audit.json')==hist.PRE,'prior')
    return ix
def protocol(tag,spec,names,uses=()):
    prev()
    base=read(D/'rank/offline_plan.json')
    require(verify('rank')=='0fe8e3cb601eec60cfeebbbf001148460673924a7134789aacebcc469e10eec1','rank')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    p={**base,'design':spec,'stage':tag}
    for k in [*names,'resume']:
        n='p4543_'+k+'.py';p['code'][n]=sha(HERE/n)
    p['dependencies']={name:verify(name) for name in uses}
    p['environment'].update(remainingGiB=3,priorSpace='25.91GiB free after replay and heads. 20 GiB reserve unchanged.')
    return p
