from p4631_late import *
def mlpanel(d,tag):
    return [i for i,r in enumerate(d['rows'])if d['pairs'][r['pair']]['panel']==tag]
def arrays(path):
    # [pair, name, order, task, side, mask, component]
    y=np.load(path/'y.npy').transpose(1,0,2)
    p=np.load(path/'mass.npy').transpose(2,1,0,3).reshape(len(y),8,-1)
    return np.concatenate([y,p],-1)
def build():
    check_write(B,3<<30)
    assert not (B/'lock.json').exists()
    d=read(B/'design.json');train=valid('fit2')
    te=mlpanel(d,'dual');tr=mlpanel(d,'fit')
    assert tr==read(train/'audit.json')['ix']
    idx=tr+te;n,m=len(tr)//24,len(te)//24
    rr=[d['rows'][i] for i in idx]
    fam=np.array([d['pairs'][r['pair']]['group']for r in rr[::24]])
    u=arrays(train).reshape(n,2,2,3,2,8,-1)
    delta=u[:,:,:,:,0]-u[:,:,:,:,1];mu=u.mean(4)
    f=np.load(B/'early1/features.npy',mmap_mode='r')
    pred={}
    def learn(k):
        if k=='word':
            from sklearn.feature_extraction.text import TfidfVectorizer
            z=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([r['text']for r in rr])
            g=(z@z.T).toarray()
        else:
            z=f[[0,8,14].index(k),idx].astype(float)
            z/=np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-10)
            z=z.reshape(len(z),-1)
            g=z@z.T/3
        # each 24-row block: form, order, task, side
        g=(g+g*g)/2
        kd=g[::2,::2]+g[1::2,1::2]-g[1::2,::2]-g[::2,1::2]
        km=(g[::2,::2]+g[1::2,1::2]+g[1::2,::2]+g[::2,1::2])/4
        yhat=np.zeros((2,m,*delta.shape[1:]),np.float32)
        means=np.zeros((2,m,*mu.shape[1:-1],15),np.float32)
        for a in range(2):
            for b in range(3):
                off=3*a+b
                for i in range(m):
                    sel=np.where(fam[:n]!=fam[i+n])[0]
                    src=(2*sel[:,None]+np.arange(2)).flatten()*6+off
                    query=12*(i+n)+np.arange(2)*6+off
                    for mat,tgt,dest in [(kd,delta,yhat),(km,mu[...,:15],means)]:
                        sub=mat[np.ix_(src,src)]
                        w=np.linalg.solve(sub+np.eye(len(src))*.1*sub.diagonal().mean(),mat[np.ix_(src,query)]).T
                        # Train source to own or opposite form. Index predictions by TARGET.
                        v=tgt[sel,:,a,b]
                        for flip,z in enumerate([v,v[:,::-1]]):
                            p0=(w@z.reshape(len(src),-1)).reshape(2,*tgt.shape[-2:])
                            dest[flip,i,:,a,b]=p0[::-1] if flip else p0
        pred['d'+str(k)]=yhat
        pred['m'+str(k)]=means
        print(time.strftime('%T'),k,yhat.shape,flush=True)
    for k in ['word',0,8,14]:learn(k)
    assert all(np.isfinite(v).all()for v in pred.values())
    np.savez(B/'forecast.npz',**pred)
    write(B/'lock.json',{str(u.relative_to(B)):sha(u) for u in [B/'forecast.npz',B/'design-note.md',B/'design.json',B/'seal.json',train/'done.json',B/'early1/done.json']})
    print(time.strftime('%F %T'),sha(B/'lock.json'))
if __name__=='__main__':build()
