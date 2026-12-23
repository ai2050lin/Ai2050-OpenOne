"""P4580 signed effect prediction, no donor activations except explicit paired control."""
from p4580_trace import *
from p4578_forecast import gain,L
def data(f):
    y=center11(take('score',f).astype('f8'))
    y-=y[:,:,:1].copy()
    return np.concatenate([y[:,0,[1,2,4,6,7]],y[:,1,4:5]],1)
def feat(f):
    vv=take('V',f)
    fields=np.zeros((len(length),11,2,8,128),'f4')
    fields[mask]=vv
    alpha=take('alpha',f)[:,0]*mask[:,None,None,:]
    w=alpha.reshape(len(length),8,5,7,11).mean((2,3))
    def weighted(x):
        return np.einsum('ngt,ntgd->ngd',w,x).reshape(len(x),-1)
    h26=unpack(np.load(Z/f'hs26_{f}.npy',mmap_mode='r')[:,2,[0,3,6]])
    h8=unpack(np.load(D77/f'h8_{f}.npy',mmap_mode='r')[:,0][mask])
    name8=np.add.reduceat(h8,np.r_[0,length.cumsum()[:-1]])
    normal=fields[:,:,0]
    return dict(name8=name8,query=h26,terminal=vv[last,0].reshape(len(length),-1),
        whole=normal.sum(1).reshape(len(length),-1)/length[:,None],weighted=weighted(normal),
        paired=weighted(normal-fields[:,:,1]))
def predict():
    features=[feat(i)for i in (0,1)]
    y=[data(i)for i in (0,1)]
    results={}
    for src in (0,1):
        def gram(x):
            v=np.concatenate([x[src][:L],x[0][L:],x[1][L:]],0).astype('f4')
            v-=mean(v[:L])
            v/=np.maximum(1.e-8,np.linalg.norm(v,axis=-1,keepdims=True))
            return v@v[:L].T
        ks={n:gram([v[n]for v in features]) for n in features[0]if n!='query'}
        q=sum(gram([v['query'][:,j]for v in features])for j in range(3))/3
        cat=length*4+np.arange(len(length))%4
        cat=np.r_[cat,cat[L:]]
        ks.update(query=q,interaction=(ks['weighted']+q+ks['weighted']*q)/3,
                  embedding=gram([np.load(A/'input.npz')['emb']]*2),
                  lengthForm=(cat[:,None]==cat[None,:L]).astype(float),mean=np.zeros_like(q))
        pred=[]
        train=y[src][:L].reshape(L,-1)
        for k in ks.values():
            coef=la.solve(k[:L]+np.eye(L),train-mean(train),assume_a='pos')
            pred.append((k[L:]@coef+mean(train)).reshape(2,-1,6,11))
        pred=np.stack(pred,2)
        np.save(B/f'pred{src}.npy',pred.astype('f4'))
        for dst in (0,1):
            res={}
            for mode in ('total','within','focus'):
                g=gain(pred[dst],y[dst][L:],mode)
                tab={lab:ci(g[:,j]) for j,lab in enumerate(ks)}
                for lab in ['query','terminal','whole','name8','lengthForm']:
                    tab['weighted-'+lab]=ci(g[:,list(ks).index('weighted')]-g[:,list(ks).index(lab)])
                res[mode]=tab
            print(src,dst,[(lab,round(res['total'][lab][2][0],4))for lab in ks])
            results[str(src)+str(dst)]=res
    save80('predict.json',results)
if __name__=='__main__':predict()
