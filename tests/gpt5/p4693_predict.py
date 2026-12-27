"""Pre-B14 batch forecast. No access to new natural scores or patch responses."""
from p4693_panel import *
from p4692_predict import estimate,gram,unit,features,center,levels

def margins(y):
    a,b=np.triu_indices(11,1)
    return y[:,a]-y[:,b]

def forecast(tag,out,doc):
    assert not (out/'arms.npz').exists()
    known=read(prior/f'{tag}_new.json')
    folder=prior/tag[0]
    trained=np.load(folder/'arms.npz')
    donor=np.array([r['cycle']for r in known])
    valid=donor!=np.arange(len(donor))
    n=len(known)
    y=center(trained['base'][:n])
    swap=center(trained['cycle_full'])
    data={}
    xparts=[]
    qparts=[]
    for k in levels:
        # Align each sentence by word mean, word end and the four trailing slots.
        old_state=np.load(folder/f'f{k}.npy',mmap_mode='r')[:n]
        new_state=np.load(out/f'f{k}.npy')
        def align(rows,state):
            frames=np.array([r['frame']for r in rows])
            first=features(state[frames==0])
            x=np.empty((len(rows),first.shape[1]))
            x[frames==0]=first
            x[frames==1]=features(state[frames==1])
            return x
        x=align(known,old_state)
        q=align(doc['rows'],new_state)
        data[f'h{k}']=estimate(gram(x,x),gram(q,x),y)
        if k in [8,14]:
            xparts.append(x)
            qparts.append(q)
    x=unit(np.concatenate(xparts,axis=1))
    q=unit(np.concatenate(qparts,axis=1))
    a,b=gram(x,x),gram(q,x)
    data['natural']=estimate(a,b,y)
    data['mean']=np.broadcast_to(y.mean(0),data['natural'].shape)
    i,j=np.array(doc['edges']).T
    r=np.flatnonzero(valid)
    d=donor[r]
    def pair_indices(matrix,left,right):
        return matrix[np.ix_(left,right)]
    def kernel(g,u,v):
        kr=pair_indices(g,u,r)
        kd=pair_indices(g,v,d)
        return .25*kr+.25*kd+.5*kr*kd
    target=swap[r]-y[d]
    data['epsilon']=estimate(kernel(a,r,d),kernel(b,i,j),target)
    data['constant']=np.broadcast_to(target.mean(0),data['epsilon'].shape)
    data['donor']=data['natural'][j]
    data['joint']=data['donor']+data['epsilon']
    train_diff=unit(x[d]-x[r])
    test_diff=unit(q[j]-q[i])
    step=estimate(gram(train_diff,train_diff),gram(test_diff,train_diff),swap[r]-y[r])
    data['difference']=data['natural'][i]+step
    assert all(np.isfinite(v).all()for v in data.values())
    name=out/'forecast.npz'
    assert not name.exists()
    np.savez(name,**data,**{k+'_55':margins(v) for k,v in data.items()})
    write(out/'lock.json',dict(time=time.strftime('%F %T'),digest=sha(name),code=sha(Path(__file__)),
         source=sha(prior/'final.json'),features={k:sha(out/f'f{k}.npy')for k in levels}))
