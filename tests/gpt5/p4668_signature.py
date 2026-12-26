"""Classify the question asked from the profile of intervention responses."""
from p4668_eval import *
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-14)
def score(tag):
    raw,r,obj,fam,kind,gold=extract(tag)
    groups=['one'+str(i)for i in range(5)]+['group5_0','group6_0']
    order=[list(raw['names']).index(j)for j in groups]
    previous={p['name']for p in read(OLD/'panel.json')}
    unseen=np.array([panel[i]['name'] not in previous for i in obj])
    result={}
    for key,branch in raw.items():
        if not key.startswith('b'):continue
        x=branch.astype(float)
        v=(x[order,:,:11]-x[:1,:,:11]).std(-1).T
        norms=np.linalg.norm(v,axis=1)
        profile=unit(v)
        train=(kind=='plant')&(fam!='null')
        centers=unit(np.stack([profile[train&(r==j)].mean(0)for j in range(2,6)]))
        magnitude=np.array([norms[train&(r==j)].mean() for j in range(2,6)])
        predicted=(profile@centers.T).argmax(-1)+2
        base=abs(norms[:,None]-magnitude).argmin(1)+2
        result[key]={}
        for status in ['latin','common','season']:
            sel=(kind==status)&unseen&(fam!='null')
            labels=r[sel]
            assert np.array_equal(labels.reshape(-1,4),np.tile(np.arange(2,6),(len(labels)//4,1)))
            h=predicted[sel]==labels
            g=base[sel]==labels
            draws=counts(fam[sel])
            delta=draws@(h.astype(float)-g)/draws.sum(1)
            top=v[sel].argmax(-1).reshape(-1,4)
            confusion=np.zeros((4,4),int)
            np.add.at(confusion,(labels-2,predicted[sel]-2),1)
            result[key][status]=dict(n=len(labels),rate=float(h.mean()),magnitude=float(g.mean()),
                gain=summary(delta),same=float((top.max(1)==top.min(1)).mean()),confusion=confusion.tolist())
    write(B/(tag+'_signature.json'),result)
if __name__=='__main__':
    check_write(B,1<<25)
    for tag in sys.argv[1:]:score(tag)
