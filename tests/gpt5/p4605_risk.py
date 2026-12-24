"""Training-set risk along the paths. Distinguish target-colour leakage and loss to the other competing colour."""
from p4605_learn import *
def inspect5(tag):
    d=ok5(tag);ld=U/jsonread(d.parent/'offline_plan.json')['design']['tags'][1]/'local'
    history=jsonread(ld/'history.json');K=np.load(ld/'stats.npz')
    s=np.load(d/'scores.npz')
    ix,pairs,z,*_=ids5();Z=z.repeat(6)
    base=s['none0'][:,tp].reshape(N,11)
    report={}
    for k,n in methods:
        for j in (0,1):
            key=name(k,n,j)
            t0=np.arange(32)*6+3*j;b=np.arange(32)*6+3*(1-j)
            r=np.r_[b,b+1,np.arange(32)*6+2,np.arange(32)*6+5]
            def gap(y):
                a=y.astype(float);v=a[np.arange(N),Z]
                a[np.arange(N),Z]=-np.inf
                return v-np.logaddexp.reduce(a,axis=1)
            h=history[key]
            ss=[K[f's{i}_{v["slot"]}']for i,v in enumerate(h)]
            ss.append(s[key][:32,tp].reshape(N,11))
            out=[]
            for i,v in enumerate(h):
                H=K[f'K{i}_{v["slot"]}']
                g=np.sqrt(np.diag(H))
                dy=gap(ss[i+1])-gap(ss[i])
                proj=H@K[f'{key}_{i}']
                rm=lambda x:float(np.sqrt(np.mean(x[r]**2)))
                moves=ss[i+1][r].argmax(-1);src=ss[0][r].argmax(-1)
                change=moves!=src
                alt=np.where(Z[r]==1,7,1)
                assert np.all(np.isin(Z,[1,7]))
                out.append(dict(gTarget=float(g[t0].mean()),gProtected=float(g[r].mean()),pred=rm(proj),actual=rm(dy),error=rm(dy-proj),
                  hits=int((ss[i+1][t0].argmax(-1)==Z[t0]).sum()),shift=int(change.sum()),damage=int((moves!=base[r].argmax(-1)).sum()),
                  toNew=int((change&(moves==Z[r])).sum()),toAlt=int((change&(moves==alt)).sum())))
            report[key]=out
            if k=='joint' and n==8:print(key,[[round(a[u],4)for u in ('gProtected','pred','actual','hits','shift','toNew','toAlt')]for a in out])
    save(U/'risk.json',report)
if __name__=='__main__':inspect5(sys.argv[1])
