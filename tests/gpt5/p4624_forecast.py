from p4624_base import *
def features():
    d=read(Z/'design.json');cal=d['ids'][:16];test=d['ids'][16:]
    v=panel();new=d['rows']
    trainix=np.array([[768+8*i+j for j in range(8)]+[16*i+j for j in range(4)]for i in cal]).flatten()
    ix=np.r_[trainix,np.array([[16*i+j for j in range(16)]for i in test]).flatten()]
    r=[*new,*[r for p in v for r in p['rows'][8:16]]]
    names=[r[i]['name']for i in ix]
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    tokens=[tok.encode(n).ids for n in names]
    lens=np.array([len(t0)for t0 in tokens])
    yield 'length',np.c_[lens,np.eye(28)[lens]]
    def words(w):
        a=['#'+str(i)for i in tok.encode(w).ids]
        return a+[w[k:k+j].lower()for j in [2,3]for k in range(len(w)-j+1)]
    vocab={j:i for i,j in enumerate(sorted(set(k for w in names for k in words(w))))}
    x=np.zeros((len(names),len(vocab)))
    for i,w in enumerate(names):
        for j in words(w):x[i,vocab[j]]+=1
    yield 'form',x
    f=np.load(Z/'capture1/inputs.npy',mmap_mode='r')
    for i,j in enumerate([0,8,14,19]):
        raw=f[i,ix].astype(float)
        raw/=np.linalg.norm(raw,axis=2,keepdims=True)
        yield 'hs'+str(j),raw.reshape(len(ix),-1)
        if j==14:
            yield 'name14',raw[:,:2].reshape(len(ix),-1)
            yield 'tail14',raw[:,2]
def main():
    check_write(Z,1<<28)
    d=read(Z/'design.json');cal=d['ids'][:16]
    old=np.load(checked23('predict1')/'grad.npy',mmap_mode='r')[cal,:8]
    labels=[]
    for z,i in enumerate(cal):
        for j,r in enumerate(panel()[i]['rows'][8:16]):
            end=len(r['ids'])
            labels.append(np.r_[old[z,j,:9],old[z,j,end-6:end]])
    ys=np.stack(labels).reshape(16,8,15,-1)
    new=np.load(done('capture1')/'fit.npz')['d'].reshape(16,4,15,-1)
    Y=np.concatenate([ys,new],1).reshape(96,2,15,-1)
    diff=Y[:,0]-Y[:,1]
    assert np.isfinite(diff).all()
    # Store predictions in a common label basis, no access to test gradients.
    keep={'basis':diff}
    for key,x in features():
        x=x/np.linalg.norm(x,axis=1,keepdims=True)
        k=x@x[:192].T;k=.5*k*(1+k)
        K=k[::2,::2]+k[1::2,1::2]-k[1::2,::2]-k[::2,1::2]
        a=K[:96];ridge=.1*np.trace(a)/96
        keep[key]=np.linalg.solve(a+ridge*np.eye(96),K[96:].T).T
    assert not (Z/'locked.json').exists()
    np.savez(Z/'forecast.npz',**keep)
    write(Z/'locked.json',dict(time=time.strftime('%F %T'),file=sha(Z/'forecast.npz'),code=sha(Path(__file__)),capture=sha(Z/'capture1/done.json')))
    print(read(Z/'locked.json'))
if __name__=='__main__':main()
