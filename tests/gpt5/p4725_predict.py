"""Transfer from P4724 training pairs only. No P4725 score inputs."""
from p4725_panel import *
from p4724_predict import unit,np
arms='native mid G -G U -U joint -joint perp -perp random -random otherG otherU otherD otherAttG otherAttU otherResidualG otherResidualU altD wrongD dropG dropU'.split()
def forecast(folder):
    train=prev/folder.name
    y=np.load(train/'dev.npy')[:12,:,:,0].astype(float)
    a=y.shape[1]*2
    y=y.transpose(1,2,0,3,4).reshape(a,-1)
    n=len(np.load(folder/'lex.npy'))
    mu=y.mean(0)
    results={}
    def store(name,p):
        results[name]=p.reshape(n//2,2,2,12,2,17).transpose(3,0,1,2,4,5)
    store('fixed',np.broadcast_to(mu,(n,2,len(mu))))
    def fit(name,vec):
        kernel=0
        for trainx,testx in vec:
            xx=np.concatenate([trainx,testx],axis=0)
            xx=unit(xx.astype(float)).reshape(len(xx),-1)/np.sqrt(xx.shape[1])
            kernel=kernel+xx@xx[:a].T/len(vec)
        store(name,mu+(kernel[a:]@np.linalg.solve(kernel[:a]+np.eye(a)*.75,y-mu)).reshape(n,2,-1))
    def lexical(d,m):
        x=np.load(d/'lex.npy')[:m].reshape(m//2,2,-1)
        return np.concatenate([x,x[:,::-1]],-1).reshape(m,1,-1)
    x=lexical(train,a);z=lexical(folder,n)
    fit('lex',[(x-x.mean(0),np.repeat(z-x.mean(0),2,axis=0))])
    for k in [0,8,14]:
        feats=[]
        for keyname in ['name','end']+(['last'] if k else []):
            def load(d,m):
                with np.load(d/f'h{k}.npz')as r:
                    x=r[keyname]
                x=x.reshape(-1,2,2,x.shape[-1]) if keyname=='last'else x[:,None,None,:].repeat(2,1)
                return x[:m].astype(float)
            x=load(train,a)[:,0];z=load(folder,n)
            for diff in [False,True]:
                delta=lambda h:h-h.reshape(-1,2,*h.shape[1:])[:,::-1].reshape(h.shape)
                tx,tt=(delta(x),delta(z)) if diff else (x-x.mean(0),z-x.mean(0))
                feats.append((tx,tt.reshape(n*2,*tx.shape[1:])))
        fit('h'+str(k),feats)
    assert all(np.isfinite(v).all()for v in results.values())
    return results
def freeze25(folder):
    np.savez(folder/'forecast.npz',**forecast(folder))
    write(folder/'forecast.json',dict(time=time.strftime('%F %T'),inputs=['lex','h0','h8','h14','P4724/dev colon'],digest=sha(folder/'forecast.npz'),dev=sha(prev/folder.name/'dev.npy'),code=sha(ROOT/'tests/gpt5/p4725_predict.py')))
