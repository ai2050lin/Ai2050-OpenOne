"""Supplementary descriptive contrasts. No additional fitting or unit selection."""
from p4756_score import *
def dot(x,y):return np.sum(x*y,axis=-1)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def split(v):
    # scene family, word, phrase. First divide role before averaging the two names
    u=v[TRAIN:].reshape(32,2,2,2,-1).astype(float)
    a=(u[:,:,:,0]-u[:,:,:,1])/2
    c=(a[:,0]+a[:,1])/2;d=(a[:,0]-a[:,1])/2
    return a,c,d
def power(c,d):
    a=dot(c,c).sum();b=dot(d,d).sum()
    return float(a/(a+b)) if a+b>1.e-12 else None
def stats(x):
    a,c,d=split(x)
    return dict(shared=power(c,d),names=ci(dot(unit(a[:,0]),unit(a[:,1]))),
        style=ci(dot(unit(a[:,:,0]),unit(a[:,:,1]))),uniqueStyle=ci(dot(unit(d[:,0]),unit(d[:,1]))))
def compare(x,y):
    _,a,b=split(x);_,c,d=split(y)
    def calc(u,v):return dict(cos=ci(dot(unit(u),unit(v))),gain=float(1-dot(u-v,u-v).sum()/dot(u,u).sum()))
    return dict(shared=calc(a,c),personal=calc(b,d))
def analyze(k):
    d=R/k;doc=read(R/(k+'.json'));points=read(d/'audit.json')['points']
    layers={}
    for j in points:
        h=np.load(d/f'h{j}.npy',mmap_mode='r')
        layers[j]=dict(last=stats(h[-1]),name=stats(h[2]))
        if j in doc['layers']:
            p=np.load(d/f'pred{j}.npz');w=np.load(d/f'write{j}.npz')
            target=w['target'][:N].astype(float)@w['W'].T
            layers[j].update(write=stats(target),forecast=compare(target,p['receiver'].astype(float)@w['W'].T))
    nat=np.load(d/f'lens{points[-1]}.npz')
    vals=nat['lp'][0].astype(float).mean(1).reshape(3,2,N)
    own=vals[0];other=vals[1][:,np.arange(N)^4]
    choose=np.arange(N)%2
    best=own[choose,np.arange(N)]
    correct=(best>np.maximum(own[1-choose,np.arange(N)],other.max(0)))[TRAIN:]
    joint=correct.reshape(32,2,2,2).all((1,3))
    # Positive-context and exact double hit under counterfactual replay; logit error correction
    M=np.load(R/(k+'_matrix.npz'));r,b=M['axes'].transpose(1,0,2)
    ok=r>abs(b)
    v=M['original'];n=v[:,0]>abs(v[:,1])
    eligible=n[0]&~n[1]&~n[2]
    free=read(d/'free.json')
    answer=np.stack([nat['target'][i+N*(i%2)]for i in range(TRAIN,N)])
    controls={}
    for name,a in [('fixAtt',5),('fixMLP',6),('fixBoth',7),('receiver',3),('shuffle',3),('random',3)]:
        col=3 if name.startswith('fix')else A.index(name)
        err=np.stack([r[a]-r[0],b[a]-b[0]],1)
        add=np.stack([r[col]-r[a],b[col]-b[a]],1)
        controls[name]=dict(opp=int(sum(dot(err,add)<0)),lower=int(sum(dot(err+add,err+add)<dot(err,err))),
            change=ci(-2*dot(err,add)-dot(add,add)),inward=ci(-2*dot(err,add)),energy=ci(dot(add,add)))
    fx=np.load(d/'effects.npz')['lp'].astype(float)
    u=(fx[:,:N]-fx[:,N:])[:,TRAIN:]/3
    parts=(u[:,::2]-u[:,1::2])/2
    check=np.abs(parts.sum(-1)-r).max();assert check<1e-6
    result=dict(joint=joint.tolist(),correct=int(correct.sum()),controlled=eligible.tolist(),naturalDouble=n[0].tolist(),
        positive=(v[0,0]>0).tolist(),twoWords=int((np.array(free)[:,:2]==answer[:,:2]).all(1).sum()),layers=layers,
        dynamic=controls,parts={q:[ci(v[:,i])for i in range(3)]for q,v in [('loss',parts[0]-parts[3]),('rescue',parts[9]-parts[3])]},
        example=[dict(i=i,lp=vals[:,:,i].tolist(),words=doc['rows'][i]['suffix'],scores=fx[:,[i,N+i]].mean(-1).tolist(),
            free=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json')).decode(free[i-TRAIN],skip_special_tokens=False))for i in range(TRAIN,TRAIN+2)])
    write(R/(k+'_extra.json'),result)
    print(k,'four',joint.sum(),'eligible',eligible.sum(),'two',result['twoWords'],'paired losses',[(t,int(sum(ok[0]&~ok[A.index(t)])))for t in ['both','receiver']])
    return result
if __name__=='__main__':
    res={k:analyze(k)for k in sys.argv[1:]or MODELS}
    if len(res)==3:
        common={q:np.argwhere(np.logical_and.reduce([s[q]for s in res.values()])).tolist() for q in ['positive','naturalDouble','controlled','joint']}
        write(R/'common.json',common);print({k:len(v)for k,v in common.items()})
