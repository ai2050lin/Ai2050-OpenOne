"""Teacher diagnostics after the blind predictions have been sealed."""
from p4582_stats import *
from p4582_fit import unit
def steps():
    start=time.monotonic()
    h=un(np.load(ENTRY/'h8.npy'))
    init=h.copy()
    free=[h.copy()for _ in M]
    teacher=[];roll=[]
    ix=jsonread(TEST/'index.json')
    need(ix['state']=='completed','stage')
    y=un(np.load(TEST/'v.npy'))
    y=np.concatenate([y[:,0],y[:,0]-y[:,1]],1)
    base=np.load(PRED/'position.npy')
    for s in range(24):
        f=TEST/f's{s+1}.npy'
        check(f,ix['files'][f.name])
        target=un(np.load(f));step=target-h
        a=[norm2(step)];w=[norm2(target-init)]
        with np.load(FIT/f'block{s}.npz')as st:
            for i,key in enumerate(M):
                def calc(x):return st['bias']+model_features(x,j,st['mu'],st['P'],i)@st[key]
                a.append(norm2(step-calc(h)))
                free[i]+=calc(free[i])
                w.append(norm2(target-free[i]))
        teacher.append(agg(np.stack(a,1),id0,j>=0))
        roll.append(agg(np.stack(w,1),id0,j>=0))
        h=target
        if (s+1)%4==0:
            t=time.monotonic()-start
            line=f'{time.strftime("%H:%M:%S")} step {s+1}/24 elapsed={t:.1f}s eta={t*(23-s)/(s+1):.1f}s'
            with (OUT/'steps.log').open('a')as fh:print(line,file=fh)
            print(line,flush=True)
    np.savez(OUT/'steps.npz',teacher=teacher,roll=roll)
    with np.load(FIT/'read24.npz')as g:
        def read(z):
            out=base+model_features(z,j,g['mu'],g['P'],3)@g['coef']
            out[j==0,1024:]=0
            return out
        for i,k in enumerate(M):
            need(np.allclose(read(free[i]),np.load(PRED/f'roll_{k}.npy'),atol=1.e-4),'rollout')
        true=read(h)
    def report(arr):
        return {name:ratio(arr[:,0]-arr[:,i+1],arr[:,0],keep)for i,name in enumerate(M)}
    tab={k:report(x)for k,x in [('attention',sum(teacher[::2])),('mlp',sum(teacher[1::2])),('all',sum(teacher)),('free',roll[-1])]}
    def err(v):return agg(norm2((v-y).reshape(-1,1024)).reshape(-1,2),id0,j>=0)
    baseline=err(base)
    tab['actual20']=[ratio((baseline-err(true))[:,i],baseline[:,i],keep)for i in range(2)]
    save(OUT/'steps.json',tab)
    for key in tab:print(key,[round(a['value'],4) for a in (tab[key]if key=='actual20'else tab[key].values())])
if __name__=='__main__':
    with threadpool_limits(limits=4):steps()
