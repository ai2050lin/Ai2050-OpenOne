"""Controls independent of evaluated species, and scoring helpers shared across P4515 panels."""
from p4515_base import *
from scipy.sparse import csr_matrix
def textmatrix(strings):
    vocab={};cols=[];ptr=[0];data=[]
    for s in strings:
        x='^'+s.lower().strip()+'$'
        for k,v in Counter(x[i:i+3] for i in range(len(x)-2)).items():
            cols.append(vocab.setdefault(k,len(vocab)));data.append(float(v))
        ptr.append(len(cols))
    a=csr_matrix((data,cols,ptr),shape=(len(strings),len(vocab)))
    return a.multiply(1/np.sqrt(np.maximum(a.multiply(a).sum(1).A1,1))[:,None]).tocsr()
def baselines15(items):
    remove={v['code']for v in items}
    others=[v for v in ref15() if v['code'] not in remove and not v['clash']]
    need(len(remove)==len(items) and not ({v['taxon']for v in items}&{v['taxon']for v in others}),'reference split')
    f=np.array([x['family'] for x in others]);g=np.array([x['genus'] for x in others])
    t=np.eye(11)[[v['gold']for v in others]]
    n=len(items);prior=np.repeat(t.mean(0)[None],n,axis=0)
    family=[];genus=[];support=[]
    for i,r in enumerate(items):
        mf=f==r['family'];mg=mf&(g==r['genus'])
        p=t[mf].sum(0)+prior[i];p=p/p.sum()
        s=t[mg].sum(0)+p
        family.append(p);genus.append(s/s.sum());support.append([int(mf.sum()),int(mg.sum())])
    def rep(z):return np.repeat(np.asarray(z)[:,None,:],2,axis=1)
    ctrl=dict(freq=rep(prior),family=rep(family),genus=rep(genus))
    lex=np.zeros((n,2,11));held=lex.copy()
    for r,key in enumerate(['taxon','common']):
        a=textmatrix([v[key] for v in items+others]);train=a[n:]
        for i in range(0,n,96):
            score=(a[i:min(i+96,n)]@train.T).toarray().round(12)
            for j,target in enumerate([lex,held]):
                for h,row in enumerate(score):
                    w=row if not j else np.where(f==items[i+h]['family'],0,row)
                    cutoff=np.partition(w,-10)[-10];above=w>cutoff;equal=w==cutoff
                    wt=w*(above+equal*(10-int(above.sum()))/equal.sum())
                    fallback=prior[i+h] if not j else t[f!=items[i+h]['family']].mean(0)
                    target[i+h,r]=(wt@t+fallback)/(wt.sum()+1)
    ctrl['spelling']=lex;ctrl['heldSpell']=held
    return ctrl,np.array(support),len(others)
def peak15(x):
    return np.where((x==x.max(-1,keepdims=True)).sum(-1)==1,x.argmax(-1),-1)
def centered15(x):
    return x-x.mean(-1,keepdims=True)
def flips15(s):
    return .5+.5*np.where(abs(s)<1e-8,0.,np.sign(s))
def pairMargin15(z,y):
    # Species first, output always last. Adjacent pairs, fixed absolute orientation.
    x=z[::2]-z[1::2]
    return x[np.arange(len(x)),...,y[::2]]-x[np.arange(len(x)),...,y[1::2]]
def average15(x):return np.asarray(x).reshape(len(x),-1).mean(1)
def fraction15(z,y,f):
    n=len(f);right=(peak15(z)==y.reshape(n,*([1]*(z.ndim-2))))
    return ci15(average15(right),f)
def grouped15(x,f):
    # Signal share relative to predicting exactly zero contrast
    den=norm(x);return lambda p:ratio(den-norm(x-p),den,f)
def cross15(x,y,f):
    # Only opposite frame, name or both as predictors. Estimate one nonnegative scalar on other families.
    a=x.reshape(len(x),-1);r=y.reshape(len(y),-1)
    slope=np.zeros(len(x))
    for group in np.unique(f):
        train=f!=group;slope[~train]=max(0,(r[train]*a[train]).sum()/max(1e-15,(a[train]**2).sum()))
    return (a*slope[:,None]).reshape(y.shape)
BASELINE15='Exclude the entire evaluated panel and all exact competing USDA codes from the external library. Reference priors: frequency, family plus one global pseudo-count, genus plus one family pseudo-count. Lowercase string character trigrams, normalized dot product, ten nearest per register with fractional ties and similarity weighting plus one frequency pseudo-count. Also exclude the test family for heldSpell. Unknown predictions never count correct.'
