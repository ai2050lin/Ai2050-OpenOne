from p4625_base import *
def features(d):
    a=d['fit']+d['test']
    names=[w for u in a for w in u['names']]
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    def form(name):
        n=name.lower()
        return ['#'+str(i)for i in tok.encode(name).ids]+[n[i:i+k]for k in (2,3)for i in range(len(n)-k+1)]
    voc={k:i for i,k in enumerate(sorted(set(q for n in names for q in form(n))))}
    x=np.zeros((len(names),len(voc)))
    for i,n in enumerate(names):
        for k in form(n):x[i,voc[k]]+=1
    yield 'form',x
    ln=np.array([len(tok.encode(w).ids)for w in names])
    yield 'length',np.c_[ln,np.eye(12)[ln]]
    ff=np.load(Y/'early1/features.npy',mmap_mode='r')
    for i,j in enumerate([0,8,14]):
        x=ff[i].astype('d')
        x/=np.linalg.norm(x,axis=-1,keepdims=True)
        yield 'hs'+str(j),x.reshape(len(x),-1)
        if j==14:
            yield 'name14',x[:,:2].reshape(len(x),-1)
            yield 'tail14',x[:,2]
def solve(d,x):
    m=len(d['fit']);n=len(d['test'])
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    c=x@x[:4*m].T
    k=.5*c*(1+c)
    g=k[::2,::2]-k[1::2,::2]-k[::2,1::2]+k[1::2,1::2]
    w=np.zeros((2*n,2*m))
    for i,r in enumerate(d['test']):
        ix=np.array([j for j,a in enumerate(d['fit'])if a['family']!=r['family']])
        # pool both directions, each training label is the OTHER naming system
        ix=(2*ix[:,None]+[0,1]).flatten()
        aa=g[np.ix_(ix,ix)]
        b=g[2*(m+i):2*(m+i+1),ix]
        w[2*i:2*i+2,ix]=np.linalg.solve(aa+.1*np.eye(len(ix))*aa.trace()/len(ix),b.T).T
    return w
def pair(y):
    return (y[:,:,::2]-y[:,:,1::2]).reshape(len(y),-1,*y.shape[3:])
def main():
    check_write(Y,1<<30)
    assert not (Y/'lock.json').exists()
    src=valid25('fit2')
    d=read(Y/'design.json');m=len(d['fit']);n=len(d['test'])
    bank={k:solve(d,x)for k,x in features(d)}
    # Predict A-B in the other name class and changes relative to original.
    # Source remains strictly one name class. Output indexed by recipient class.
    flip=lambda l:np.arange(2*l)^1
    w=bank['hs14'][flip(n)][:,flip(m)]
    y=np.load(src/'y.npy').astype(float)
    target=pair(y-y.mean(-1,keepdims=True))
    label=np.load(src/'d.npy',mmap_mode='r')
    dc=np.empty((len(y),n*2,15,5120),'f')
    for i in range(len(y)):
        dy=pair(label[i:i+1])[0]
        dc[i]=(w.astype('f')@dy.reshape(2*m,-1)).reshape(-1,15,5120)
    bank['pred11']=np.einsum('ij,kjl->kil',w,target)
    bank['predD']=dc
    bank['sameFitSwap']=bank['hs14'][flip(n)]
    np.savez(Y/'forecast.npz',**bank)
    info=dict(time=time.strftime('%F %T'),file=sha(Y/'forecast.npz'),code=sha(Path(__file__)),fit=sha(src/'done.json'),early=sha(Y/'early1/done.json'),design=sha(Y/'design.json'))
    write(Y/'lock.json',info);print(info)
if __name__=='__main__':main()
