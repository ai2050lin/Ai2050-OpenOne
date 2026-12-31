"""Additional diagnostics, no re-fitting or new intervention selection."""
from p4757_score import *
def audit_open(k):
    d=R/k;doc=read(R/(k+'.json'))
    a=np.load(d/'output.npz');raw=np.load(d/'effects.npz')
    ids=np.arange(TRAIN,N);ii=np.arange(len(ids))
    goal=raw['target'][ids+N*(ids%2),1]
    other=raw['target'][ids+N*(1-ids%2),1]
    col={u[0]:i for i,u in enumerate(doc['cols'])}
    l=a['logits'][:,ids]
    delta=l[:,ii,[col[v]for v in goal]]-l[:,ii,[col[v]for v in other]]
    ref=raw['lp'][:,ids+N*(ids%2),1]-raw['lp'][:,ids+N*(1-ids%2),1]
    error=float(abs(delta-ref).max());assert error<.005
    top=a['tokens'][:,ids,0]
    shortlist=np.array(list(col))[l.argmax(-1)]
    def stats(p):
        return {key:dict(first=int((p[i]==goal).sum()),both=int((p[i]==goal).reshape(-1,2).all(1).sum()),change=int((p[i]!=p[0]).sum()),lost=int(((p[i]!=goal)&(p[0]==goal)).sum()))for i,key in enumerate(A)}
    fg=np.load(d/'forecast.npz')
    ans=margins(raw['lp'])
    worst=ans[:,:,0]-abs(ans[:,:,1])
    gain=worst[doses]-worst[3]
    est=fg['pred'];base=est[0]+est[1]
    moves=base+est[2:]
    dy=moves[:,:,0]-abs(moves[:,:,1])-base[:,0]+abs(base[:,1])
    dev=slice(0,TRAIN//2)
    actual=gain[:,H];theory=dy[:,H]
    return dict(error=error,full=stats(top),restricted=stats(shortlist),size=len(col),freeCommon=int((raw['first'][0,ids,0]==raw['target'][ids,0]).sum()),
        doseOrder=doses,trainingGain=gain[:,dev].mean(1).tolist(),predGain=theory.mean(1).tolist(),realGain=actual.mean(1).tolist(),
        oracle=ci(actual.max(0)),oracleWins=int((actual.max(0)>0).sum()))
if __name__=='__main__':
    for k in MODELS:
        o=audit_open(k)
        print(k,o['full']['clean'],o['restricted']['clean'],o['full']['both'],o['freeCommon'],o['realGain'])
        write(R/(k+'_open.json'),o)
