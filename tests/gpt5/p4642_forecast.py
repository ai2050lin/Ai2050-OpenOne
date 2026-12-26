from p4642_base import *
from sklearn.feature_extraction.text import TfidfVectorizer
def design(rr,swap=False):
    ids=[];ms=[]
    for o in rr:
        a=o[s.tag];l=a['start'];r=a['end'];k=a['k'];v=a['ids']
        if swap:v=v[:l]+v[r-k:r]+v[l:r-k]+v[r:]
        g=np.zeros((5,22),np.float32);g[1:,l:r]=-1
        g[1,r-1]=1;g[2,l]=1
        if swap:
            g[3,l:l+k]=1;g[4,l+k-1]=1
        else:
            g[3,r-k:r]=1;g[4,np.array(a['random'])+l]=1
        assert (abs(g[1:]).sum(1)==r-l).all()
        ms.append(g);ids.append(dict(ids=v))
    return ids,t.tensor(np.stack(ms),device='cuda')
def train42(rr,feat,Y,tr):
    c=Y.copy();c[:,1:]-=c[:,:1];c-=c.mean(-1,keepdims=True)
    top=np.argsort(-c[:,0])[:,:4];p=np.zeros_like(c[:,0]);np.put_along_axis(p,top,1,axis=1)
    out={};N=len(rr);label=np.c_[c.reshape(len(tr),-1),p].astype(float)
    def save(key,a):
        out[key]=a[:,:55].reshape(N,5,11);out[key+'_rank']=a[:,55:]
    def fit(key,K):
        avg=K[tr].mean(0);K=K-avg;K-=K.mean(1,keepdims=True)
        mu=label.mean(0)
        w=np.linalg.solve(K[tr]+np.eye(len(tr))*.1,label-mu)
        save(key,mu+K@w)
    def gram(x):
        v=flat(x);z=v@v[tr].T
        return .5*(z+z*z)
    save('mean',np.tile(label.mean(0),(N,1)))
    seq=[v[s.tag]for v in rr]
    length=np.array([[o['end']-o['start'],o['k'],v['form']]for o,v in zip(seq,rr)])
    fit('length',np.exp(-((length[:,None]-length[tr])**2).sum(-1)*.5))
    h=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([v['name']for v in rr])
    k=(h@h[tr].T).toarray();fit('char',.5*(k+k*k))
    joint=0.
    for key,z in feat.items():
        avg,end,query,word,prior=z.transpose(1,0,2)
        name=(gram(avg)+gram(end))/2
        fit(key,name)
        # Use no held-out centering. Absolute query state including template differences.
        joint+=(name*2+gram(word)+gram(prior)+gram(query))/20
    fit('joint',joint)
    np.savez(s.out/'forecast.npz',**out)
    write(s.out/'lock.json',dict(time=time.time(),tr=tr.tolist(),hash=sha(s.out/'forecast.npz'),train=sha(s.out/'fit.npy'),script=sha(Path(__file__))))
