"""Exploratory alias controls. Angular advantage by plant pair after projecting out known colors."""
from p4719b_score import *
import re
def check_alias(tag):
    f=verify_b(tag);a=dict(np.load(f/'test.npz'))
    m=read(R/f'{tag}.json');rows=m['donors'][::2];pairs=read(R/'pairs.json')
    n=len(pairs);idx=np.arange(2*n)^1
    z=response(a['plant'])-response(a['common'][0])[:,:,None,None]
    codes=np.array([q['gold'][0] for p in pairs for q in p])
    sizes=[len(v['name'])for v in rows]
    sameGen=[];sameLength=[];lowSpelling=[];noCue=[]
    for i,(q,r)in enumerate(pairs):
        sameGen.append(q['names'][0].split()[0]==r['names'][0].split()[0])
        sameLength.append(sizes[i*2]==sizes[i*2+1])
        def grams(w):
            s=re.sub('[^a-z]','',w.lower())
            return set(s[j:j+3]for j in range(len(s)-2))
        lowSpelling.append(not any(grams(x['names'][0])&grams(y['names'][1])for x in (q,r)for y in (q,r)))
        noCue.append(not any(w in x['names'][1] for x in (q,r) for w in ['scarlet','gold','crimson','ivory','lemon','rose','chocolate','violet','snow','silver','amber','ruby']))
    assert all(sizes[i]==sizes[2*n+int(idx[i-2*n])] for i in range(2*n,4*n))
    def advantage(y):
        t,s=y[:,:,0],y[:,:,1]
        return (cos(t,s)-cos(t,s[:,:,idx])).reshape(N,2,n,2).mean((1,3))
    v=advantage(z)
    assert np.allclose(v.mean(),read(R/f'{tag}_score.json')['match']['diff'][0])
    def subset(t,flag):
        keep=np.flatnonzero(flag);k=len(keep)
        if k<2:return dict(count=k,diff=None)
        rng=np.random.default_rng(47190+k)
        w=np.zeros((4001,k));w[0]=1
        np.add.at(w[1:],(np.arange(4000)[:,None],rng.integers(k,size=(4000,k))),1)
        return dict(count=k,diff=ci(((W()@t[:,keep])*w).sum(1)/(N*k)))
    g=np.eye(11)[codes]-1/11
    proj=z-((z*g).sum(-1,keepdims=True)/(10/11))*g
    assert np.max(abs((proj*g).sum(-1)))<1e-6
    out={k:subset(v,flag)for k,flag in dict(genus=sameGen,length=sameLength,noTrigram=lowSpelling,noCue=noCue).items()}
    out['projected']=subset(advantage(proj),np.ones(n))
    out['rawPair']=v.mean(0).tolist()
    # test directional match on within-pair contrasts, removing all pair means
    dif=z[:,:,:,::2]-z[:,:,:,1::2]
    strict=cos(dif[:,:,0],dif[:,:,1]).mean(1)
    out['withinPair']=subset(strict,np.ones(n))
    out['genusPairs']=sameGen;out['lengthPairs']=sameLength
    print(tag,{k:(v['count'],np.round(v['diff'],4).tolist() if v['diff']else None)for k,v in out.items()if isinstance(v,dict)})
    write(R/f'{tag}_specificity.json',out)
if __name__=='__main__':
    check_write(R,1<<26)
    for tag in sys.argv[1:]or MODELS:check_alias(tag)
