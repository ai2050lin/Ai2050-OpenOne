from p4627_cause import *
def scalar(y):
    # [mask, item] (columns 1/9 blue white; 11/12 alternate opposite)
    return np.where(np.arange(y.shape[1])%6<4,y[:,:,1]-y[:,:,9],y[:,:,11]-y[:,:,12]).astype('float64')
def label(y):
    u=scalar(y[:8])
    return (u-u[:1])[:,::2]-(u-u[:1])[:,1::2]
def gram(x,idx,rr):
    if x=='word':
        from sklearn.feature_extraction.text import TfidfVectorizer
        z=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([rr[i]['text']for i in idx])
        g=(z@z.T).toarray()
    else:
        z=np.load(U/'atlas1'/f'f{x}.npy',mmap_mode='r')[idx].astype('float64')
        z=z/np.maximum(np.linalg.norm(z,axis=2,keepdims=True),1e-9)
        z=z.reshape(len(z),-1)
        g=(z@z.T)/3
    # role interaction without answer supervision
    pos=np.arange(len(idx))//2%6
    k=(g+g*g)*.5*(.2+.8*(pos[:,None]==pos[None,:]))
    return k[::2,::2]-k[::2,1::2]-k[1::2,::2]+k[1::2,1::2]
def dofit():
    check_write(U,2<<30)
    fit=verify27('fit1');d=read(U/'design.json');rr=mainrows(d)
    tr,te=subset(d,True),subset(d,False)
    assert not set(rr[i]['pair']for i in tr)&set(rr[i]['pair']for i in te)
    assert read(fit/'audit.json')['ix']==tr
    mat=label(np.load(fit/'y.npy')).T
    assert len(mat)==14*12
    f={}
    for key0 in ['word',0,8,14]:
        g=gram(key0,tr+te,rr)
        a,b=g[:len(mat),:len(mat)],g[len(mat):,:len(mat)]
        y=b@np.linalg.solve(a+.1*a.diagonal().mean()*np.eye(len(mat)),mat)
        f[str(key0)]=y.reshape(-1,2,2,3,8)
    assert not (U/'locked.json').exists()
    np.savez(U/'forecast.npz',**f)
    write(U/'locked.json',{str(x.relative_to(U)):sha(x)for x in [U/'forecast.npz',U/'arms.md',fit/'done.json',U/'atlas1/done.json',U/'seal.json']})
    print(time.strftime('%F %T'),sha(U/'locked.json'))
if __name__=='__main__':dofit()
