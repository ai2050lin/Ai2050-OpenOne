"""Exploration: do the singleton and pair contrasts of one surface form carry to another?"""
from p4664_analyze import *
check_write(B,1<<27)
ids=[k for k in range(64) if k.bit_count()>=3]
def coeff(x):
    a=np.zeros_like(x[ids])
    b=a.copy()
    for j,k in enumerate(ids):
        for i in range(6):
            m=1<<i
            if k&m:
                a[j]+=x[m]-x[0]
                for h in range(i):
                    l=1<<h
                    if k&l:b[j]+=x[m|l]-x[l]-x[m]+x[0]
    return a,b
for tag in ['qwen','glm']:
    y=np.load(B/(tag[0]+'1')/'scores.npz')['pos'][:64].astype(float).reshape(64,2,2,38,11)
    x=marg(y,np.array([o['gold']for o in objects]))
    a,b=coeff(x)
    actual=x[ids]-x[0]
    def rel(z):
        return [float(np.linalg.norm(z[:,:,q])/np.linalg.norm(actual[:,:,q])) for q in [0,1]]
    r={}
    for k,aa,bb in [('local',a,b),('other_prompt',a[:,:,::-1],b[:,:,::-1]),('other_name',a[:,::-1],b[:,::-1])]:
        r[k]=dict(first=rel(actual-aa),second=rel(actual-aa-bb),local_first_external_pairs=rel(actual-a-bb))
    for i,q in enumerate(['typical','usual']):
        assert abs(r['local']['second'][i]-read(B/(tag+'_audit.json'))[q]['pair_error'])<1e-7
    write(B/(tag+'_transfer.json'),r)
    print(tag,r)
