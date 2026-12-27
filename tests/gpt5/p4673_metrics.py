"""Score by matched family. All comparisons keep both names and control order."""
from p4673_panel import *
panel=read(B/"panel.json")["test"]
frames=[0,1,2,4,8,16]
num=96
pairs=24
counts=np.random.default_rng(4673).multinomial(pairs,[1/pairs]*pairs,size=20000)
outer=np.repeat([x["outer"] for x in panel],2)
inner=np.repeat([x["inner"] for x in panel],2)
labels=np.where(np.arange(32)[None]%2,inner[:,None],outer[:,None])


def load(tag):
    path=B/tag[0]
    for file,h in read(path/"done.json").items():
        assert sha(path/file)==h
    assert read(path/"plan.json")["seal"]==sha(B/"seal.json")
    assert read(path/"prediction.json")["sha"]==sha(path/"forecast.npz")
    assert (path/"prediction.json").stat().st_mtime<(path/"effects.npz").stat().st_mtime
    return [{k:v.astype(float) for k,v in np.load(path/(stem+".npz")).items()} for stem in ("effects","forecast")]


def save(filename,records):
    with (B/filename).open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)


def group_mean(x):
    return x.reshape(pairs,-1).mean(1)


def interval(x):
    m=group_mean(x)
    return [float(m.mean()),*np.quantile(counts@m/pairs,[.0125,.9875]).tolist()]


def center(x):
    return x-x.mean(-1,keepdims=True)


def residual(x):
    return x-x.mean(0,keepdims=True)-x.mean(1,keepdims=True)+x.mean((0,1),keepdims=True)


def energy(x):
    return float(np.mean(x**2))


def margin(x,lab):
    best=np.where(np.arange(11)==lab[...,None],-np.inf,x).max(-1)
    return np.take_along_axis(x,lab[...,None],axis=-1)[...,0]-best


def R(err,base):
    return 1-float(np.sum(err**2)/np.sum(base**2))


def predictions(z,pred):
    y=center(z[:,:32])
    m=margin(y,labels)
    dm=margin(pred["mean"],labels)-m
    errors={}
    result={}
    actual=residual(y)
    order=np.argsort(y,axis=-1)[:,:,-2:]
    near=np.diff(np.take_along_axis(y,order,-1),axis=2)[:,:,0]<=1
    for key,p in pred.items():
        s=center(p)
        e=margin(s,labels)-m
        d=residual(s)-actual
        errors[key]=(e,d)
        flip=y[:,1::2]-y[:,::2]
        guess=s[:,1::2]-s[:,::2]
        correct=(s.argmax(-1)==y.argmax(-1))
        result[key]=dict(mse=energy(e),marginR=R(e,dm),interactionR=R(d,actual),
                         winner=float(correct.mean()),near=int(near.sum()),nearWinner=float(correct[near].mean()),
                         focusR=R(guess-flip,flip),sign=float(((m+e>0)==(m>0)).mean()))
    for k in ["h0","h4","h8","last"]:
        ea,da=errors[k+"_add"]
        ej,dj=errors[k+"_joint"]
        result[k+"_joint"]["marginGain"]=interval(ea**2-ej**2)
        result[k+"_joint"]["interactionGain"]=interval(da**2-dj**2)
    return result


def effects(z):
    out={}
    y=center(z[:,:32])
    different=outer!=inner
    def old_new(a):
        mat=y[different]
        return np.take_along_axis(mat,a[different,None,None].repeat(32,1),-1)[...,0]
    focus=old_new(inner)-old_new(outer)
    for j,label in enumerate(factors):
        ix=np.flatnonzero((np.arange(32)&(1<<j))==0)
        diff=y[:,ix+(1<<j)]-y[:,ix]
        shared=diff.mean(0,keepdims=True)
        p=y[:,ix].argmax(-1)
        q=y[:,ix+(1<<j)].argmax(-1)
        out[label]=dict(changed=int((p!=q).sum()),total=int(p.size),rms=energy(diff)**.5,
                        common=energy(shared)/energy(diff),signedMean=center(diff).mean((0,1)).tolist(),
                        first=int((p==labels[:,ix]).sum()),second=int((q==labels[:,ix+(1<<j)]).sum()))
    out["qualified"]=dict(different=int(different.sum()),shift=float((focus[:,1::2]-focus[:,::2]).mean()),
                          joint=int(((focus[:,1::2]>0)&(focus[:,::2]<0)).sum()),
                          both=int(((y[different,::2].argmax(2)==outer[different,None])&
                                    (y[different,1::2].argmax(2)==inner[different,None])).sum()),
                          orderChanged=int((z[:,0].argmax(1)!=z[:,32].argmax(1)).sum()),
                          orderRMS=energy(center(z[:,0]-z[:,32]))**.5)
    return out

