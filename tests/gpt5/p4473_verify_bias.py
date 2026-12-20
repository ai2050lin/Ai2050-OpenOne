"""Recompute cross-fitted color effects from the original per-arm logits with independent least squares."""
import p4473_bias as b
import p4473_verify as v
import numpy as np
from p4473_keys import BASE,check_write,file_sha,read,need,save,HERE,floats,HUES
def verify():
    check_write(BASE,2**20)
    need(file_sha(BASE/'verified_all.json')==b.REF,'parent receipt')
    before=read(BASE/'verified_all.json')
    rec=v.stage(b)
    rows=b.design()[1]['cases']
    f=read(b.D/'folds.json')
    raw=np.load(b.u.D/'scores.npy').astype(float)
    z=floats(np.load(b.u.D/'units.npy'))[:,0,-1,0].astype(float)
    scores=raw[:,2,:11]-raw[:,0,:11]
    scores-=scores.mean(axis=1,keepdims=True)
    W=np.zeros(11);W[HUES.index('white')]=1
    W-=W.mean()
    report=read(b.D/'conclusion.json')
    with np.load(b.D/'predictions.npz') as data:
        for i in range(40):
            test=np.arange(i*4,i*4+4);omit={rows[j]['family'] for j in test}
            train=[j for j in range(160) if all(rows[m]['family'] not in omit for m in range(j//4*4,j//4*4+4))]
            need(f[i]['train']==train and sorted(omit)==f[i]['exclude'],'isolation')
            for x,white,full in [(z,'white_z','vector_z'),(np.ones(len(z)),'constant','constant11')]:
                co=np.linalg.lstsq(x[train,None],scores[train],rcond=None)[0]
                a=x[test,None]@co
                need(np.allclose(a,data[full][test],atol=1e-10,rtol=1e-10),'vector fit')
                b0=(a@W)/(W@W)
                need(np.allclose(np.outer(b0,W),data[white][test],atol=1e-10,rtol=1e-10),'projection')
        for name,arr in data.items():
            err=1-np.linalg.norm(scores-arr)**2/np.linalg.norm(scores)**2
            pred=raw[:,0,:11]+arr
            hit=(np.argmax(pred,1)==np.argmax(raw[:,2,:11],1))&((pred.max(1)[:,None]==pred).sum(1)==1)
            need(abs(err-report[name+'_all']['recovery'])<1e-10 and int(hit.sum())==report[name+'_all']['hit'],'report')
    receipt=dict(parent=b.REF,code=file_sha(HERE/'p4473_verify_bias.py'),bias=rec,folds=40,
                 local_only=True,stages_checked=9,bytes=before['bytes']+rec['bytes'])
    out=BASE/'completion.json'
    if not out.exists():save(out,receipt)
    need(read(out)==receipt,'completion')
    print(receipt['bytes'],file_sha(out))
if __name__=='__main__':verify()
