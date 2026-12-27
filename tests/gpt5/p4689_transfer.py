"""Post-hoc transfer test suggested by Qwen. Compare intercept vs object response errors.
Do not merge with the initial prediction or claim blindness for these categories."""
from p4689_review import *
def transfer(tag):
    rows,y,p=load(tag,'food')
    obj=np.array([r['obj']for r in rows])
    domain=np.array([r['category']for r in rows])
    role=np.array([r['role']for r in rows])
    frame=np.array([r['frame']for r in rows])
    baseline=y[:,0]
    x=p['14'][:,0]
    e=baseline-x
    preds={'sealed':x}
    for option in ['offset0','offsetSame','meanSame']:
        preds[option]=np.zeros_like(x)
        for cat,l,f in itertools.product(sorted(set(domain)),range(2),range(3)):
            i=(domain==cat)&(role==l)&(frame==f)
            other=(domain!=cat)&(role==l)&(frame==(0 if option=='offset0'else f))
            assert len(set(obj[i])&set(obj[other]))==0 and other.sum()==48
            preds[option][i]=baseline[other].mean(0)if option=='meanSame'else x[i]+e[other].mean(0)
    out={}
    for f in [1,2]:
        i=frame==f
        j=frame==0
        a=baseline[i]
        best=a.argsort(-1)
        out[f]={}
        for key,Y in preds.items():
            out[f][key]=dict(hits=int((Y[i].argmax(-1)==a.argmax(-1)).sum()),
                mae=np.abs(gap(a,best)-gap(Y[i],best)).mean(),
                byCategory={c:int((Y[i&(domain==c)].argmax(-1)==baseline[i&(domain==c)].argmax(-1)).sum()) for c in set(domain)},
                wording=flip(baseline[j],a,Y[j],Y[i]))
    write(B/f'{tag}_transfer.json',out)
    for f,d in out.items():print(tag,f,[(key,round(float(v['mae']),3),v['hits'],v['wording']['tp'],v['wording']['fp']) for key,v in d.items()])
if __name__=='__main__':
    for tag in sys.argv[1:]or models:transfer(tag)
