"""Frozen transfer. P4725 labels never mix with this run's outcomes."""
from p4726_panel import *
from p4724_predict import unit,np
def predict26(d):
    src=prev/d.name
    train=np.load(src/'scores.npy')[:10,:240].astype(float)
    n=len(np.load(d/'lex.npy'));a=480
    y=train.transpose(1,2,0,3,4,5).reshape(a,-1)
    mu=y.mean(0);pred={}
    def save(k,z):pred[k]=z.reshape(n//2,2,10,2,2,17).transpose(2,0,1,3,4,5)
    save('fixed',np.broadcast_to(mu,(n,len(mu))))
    def fit(k,parts):
        matrix=sum(x@x[:a].T for x in parts)/len(parts)
        save(k,mu+matrix[a:]@np.linalg.solve(matrix[:a]+.75*np.eye(a),y-mu))
    def join(u,v):
        return np.concatenate([u[:a],v]).astype(float)
    lex=join(np.load(src/'lex.npy'),np.load(d/'lex.npy'))
    partner=lambda x:x.reshape(-1,2,*x.shape[1:])[:,::-1].reshape(x.shape)
    lex=np.concatenate([lex,partner(lex)],-1)
    fit('lex',[unit(lex-lex[:a].mean(0))])
    for k in [0,8,14]:
        features=[]
        for keyname in ['name','end']+(['last']if k else []):
            def load(d):
                with np.load(d/f'h{k}.npz')as f:x=f[keyname]
                return x.reshape(-1,4 if keyname=='last'else 1,x.shape[-1])
            h=join(load(src),load(d))
            for v in [h-h[:a].mean(0),h-partner(h)]:
                features.append(unit(v).reshape(n+a,-1)/np.sqrt(h.shape[1]))
        fit('h'+str(k),features)
    assert all(np.isfinite(x).all()for x in pred.values())
    return pred
def freeze26(d):
    np.savez(d/'forecast.npz',**predict26(d))
    write(d/'forecast.json',dict(time=time.strftime('%F %T'),digest=sha(d/'forecast.npz'),targets=sha(prev/d.name/'scores.npy'),inputs=['lex','h0','h8','h14','P4725 within (120)']))
