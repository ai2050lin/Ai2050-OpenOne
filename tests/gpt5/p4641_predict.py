from p4641_base import *
from p4639_predict import cross,TfidfVectorizer
def main():
    check_write(Z,1<<28)
    assert not (Z/'lock.json').exists()and not (Z/'hold1').exists()
    r=read(M/'design.json')['rows'];f=valid41('fit1');ft=valid39('early1')
    train=np.array(read(f/'audit.json')['ix']);assert train.tolist()==read(M/'fit1/audit.json')['ix']
    y,w=np.load(M/'fit1/y.npy').astype(float);v=np.load(f/'y.npy')[1].astype(float)
    y=np.stack([y,w-y,v-y],1);y-=y.mean(-1,keepdims=True)
    feat=np.load(ft/'feat.npz');x=feat['x20'].astype(float)
    n=np.array([o['n'] for o in r])[:,None]
    rest=(x[:,0]*n-x[:,1])/(n-1).clip(1)
    char=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([o['name']for o in r])
    ps={};zs={};spectra={}
    for suffix,ix in [('',np.arange(len(train))),('_sci',np.arange(0,len(train),2))]:
        tr=train[ix];v=y[ix].reshape(len(ix),-1);mu=v.mean(0)
        def save(k,p):
            a,b,c=p.reshape(len(r),3,11).transpose(1,0,2)
            ps[k+suffix]=np.stack([a,b,c,b-c],1)
        save('mean',np.tile(mu,(len(r),1)))
        def fit(k,K,ranked=False):
            avg=K[tr].mean(0)
            w=K-avg;w-=w.mean(1,keepdims=True)
            a,u=np.linalg.eigh(w[tr]);a=a[::-1].clip(0);u=u[:,::-1]
            z=w@u/np.sqrt(a.clip(1e-10))
            b=z[tr].T@(v-mu)/(a[:,None]+.1)
            for j in ([4,16,64,256]if ranked else []):
                save('r'+str(j),mu+z[:,:j]@b[:j])
            p=mu+z@b;save(k,p)
            assert np.max(abs(p-(mu+w@np.linalg.solve(w[tr]+.1*np.eye(len(tr)),v-mu))))<1.e-6
            if ranked:
                zs[k+suffix]=z;zs['decoder'+suffix]=b;zs['mean'+suffix]=mu
                spectra[k+suffix]=(a.cumsum()/a.sum()).tolist()
        c=(char@char[tr].T).toarray();fit('char',(c+c*c)/2)
        for name in ['x0','x8','x14','x20']:
            h=feat[name];pair=(cross(h[:,0],tr)+cross(h[:,1],tr))/2
            fit(name,pair)
        q=x[:,2].copy()
        for j in [0,1]:q[j::2]-=q[tr+j].mean(0)
        fit('full',(2*pair+cross(q,tr)+cross(rest,tr))/4,True)
        print(time.strftime('%T'),suffix,len(tr))
    np.savez(Z/'states.npz',**zs);np.savez(Z/'forecast.npz',**ps)
    paths=[Z/'seal.json',Z/'states.npz',Z/'forecast.npz',f/'done.json',Path(__file__),Path(__file__).with_name('p4641_matrix.py')]
    write(Z/'lock.json',dict(time=time.strftime('%F %T'),spectrum=spectra,files={p.relative_to(ROOT).as_posix():sha(p)for p in paths}))
if __name__=='__main__':main()
