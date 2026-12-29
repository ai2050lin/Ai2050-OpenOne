"""Exploratory counterexample: can equal-length state geometry predict rescue without the readout?"""
from p4742_score import *
def check(tag):
    d=R/tag;end=read(R/(tag+'.json'))['model']['blocks'];m=np.load(d/'map.npz')
    labels=read(d/'arms.json');L=dict(zip(labels,np.load(d/'scores.npz')['logits'].astype(float)))
    y=mse(L['dropLate']-L['nat'])-mse(L['alias']-L['nat'])
    i=np.arange(len(y));obs=y.reshape(-1,8).mean(1)>0
    out={}
    for k in [14,20,end-6,end-5,'added']:
        x=m['h'+str(k)].astype(float) if k!='added'else m['h'+str(end-5)].astype(float)-m['h14']
        u=unit(x-x[i^4]);z=dot(u,u[i^2]).reshape(-1,8).mean(1)
        out[str(k)]={}
        for name,sel in [('daily',np.arange(192)),('plant',np.arange(192,392))]:
            pos=z[sel][obs[sel]];neg=z[sel][~obs[sel]]
            auc=.5+.5*np.sign(pos[:,None]-neg[None,:]).mean()
            pred=z[sel]>.5
            out[str(k)][name]=dict(n=len(sel),auc=auc,correct=int((pred==obs[sel]).sum()),majority=max(len(pos),len(neg)),
                  forecast=int(pred.sum()),improve=len(pos),tp=int((pred&obs[sel]).sum()),median=np.median(z[sel]))
    write(R/f'{tag}_alignment.json',out)
    print(tag,[(k,round(a['daily']['auc'],3),round(a['plant']['auc'],3))for k,a in out.items()],out['added'])
if __name__=='__main__':
    for tag in MODELS:check(tag)
