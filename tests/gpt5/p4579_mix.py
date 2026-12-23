"""Secondary: can three measured Q increments predict the Q increment on top of KV?"""
from p4579_stats import *
def variables(f):
    s=center11(scores79(f))[:,:4,:8]
    feats=np.stack([s[:,:,1]-s[:,:,0],s[:,:,3]-s[:,:,2],s[:,:,5]-s[:,:,4]],2)
    return feats,s[:,:,7]-s[:,:,6],s[:,:,6]-s[:,:,0]
def train(x,y):
    return np.linalg.lstsq(x.transpose(0,1,3,2).reshape(-1,3),y.reshape(-1),rcond=None)[0]
def run():
    data=[variables(f) for f in (0,1)]
    train_n=568
    out={}
    for src,(x,y,base) in enumerate(data):
        shared=train(x[:train_n],y[:train_n])
        cond=np.stack([train(x[:train_n,j:j+1],y[:train_n,j:j+1])for j in range(4)])
        result={}
        for dst,(a,t,b0) in enumerate(data):
            guesses=dict(zero=np.zeros_like(t),one=a[:,:,0],second=a[:,:,1]+a[:,:,2]-a[:,:,0],
                 shared=shared@a,conditional=np.einsum('jk,njkd->njd',cond,a))
            def energy(z):
                return boot(mse(z).reshape(N,4,4).sum(1),splits['new'])
            err={k:energy(t-z) for k,z in guesses.items()}
            # target y_QKV - y_KV and complete response y_QKV - y_0 respectively
            r={k:1-v/err['zero']for k,v in err.items()}
            r['conditional-shared']=r['conditional']-r['shared']
            result[str(dst)]=dict(residual={k:ci(v) for k,v in r.items()},
                full={k:ci(1-v/energy(t+b0))for k,v in err.items()})
            print(src,dst,'conditional incremental R',np.round(r['conditional'][0],3))
        out[str(src)]=dict(shared=shared.tolist(),conditional=cond.tolist(),tests=result)
    save(O/'mix.json',dict(estimated=out,code=sha(Path(__file__)),scope='Exploratory after long effects. Train old plants. No test QKV or opposite goal inputs. Uses six operations plus baseline.'))
if __name__=='__main__':run()
