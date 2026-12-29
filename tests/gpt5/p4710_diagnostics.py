"""Post hoc. Remove template effects with matched triples 18 groups apart. Never refit on main outcomes."""
from p4710_causal import *
def diag(tag):
    doc,y,cal,pr,co,arms=load(tag);y=y[:576]
    for j in range(288):
        x=doc['rows'][j]['ids'];z=doc['rows'][j+288]['ids']
        assert all(a==b or i-len(x)in [-33,-32,-25,-24,-17,-16] for i,(a,b) in enumerate(zip(x,z)))
    def resid(x):return x[:len(x)//2]-x[len(x)//2:]
    def result(x,xhat):
        o=resid(x);q=resid(xhat)
        var=lambda t:(t**2).reshape(18,-1).sum(1)
        return ci(var(o)-var(o-q),var(o))
    ct,dt=split(y)
    info={}
    for method in ['pair0','pair8','pair14','lex14','tail14','plain14']:
        cp,dp=split(pr[method][:576]);data={}
        for j,ix in [('all',np.arange(len(dt))),('exact',np.where(np.arange(288)%2==0)[0]),('near',np.where(np.arange(288)%2==1)[0])]:
            c,d=ct[ix],dt[ix];f,g=cp[ix],dp[ix]
            var=lambda a:(a*a).reshape(36,-1).sum(1)
            data[j]=dict(matchedC=result(c,f),matchedD=result(d,g),D=ci(var(d)-var(d-g),var(d)),
                sign=ci(((d*g).sum(1)>0).reshape(36,-1).mean(1)),Cpart=float(var(c-f).sum()/(var(c-f)+var(d-g)).sum()))
        info[method]=data
    # Compare generalized dose predictions on unseen triples by lexical family.
    t=np.stack([center(arms[str(j)])for j in range(len(doses))])
    for subset,ix in [('positive',[0,1,2,3,4,5,8,9,10,11]),('negative',[6,7])]:
        table={}
        for k in range(3):
            a=np.arange(576)//16%3==k
            err=lambda z:float(((z[ix][:,a]-t[ix][:,a])**2).sum())
            table[k]={m:1-err(z)/err(co['flat']) for m,z in co.items()}
        info[subset]=table
    write(R/f'{tag}_diag.json',info)
    print(tag,'C,D matched and D sign',np.round([info['pair14']['all'][z]for z in ['matchedC','matchedD','sign']],3))
    print('D orig,near',np.round([info['pair14'][x]['D']for x in ('exact','near')],3))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:diag(tag)
