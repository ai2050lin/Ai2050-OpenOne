from p4625_forecast import *
from p4625_route import arms
def sq(x):return np.einsum('...d,...d->...',x,x,dtype=np.float64)
def dot(x,y):return np.einsum('...d,...d->...',x,y,dtype=np.float64)
def cosine(x,y):return dot(x,y)/np.maximum(1e-16,np.sqrt(sq(x)*sq(y)))
class Group:
    def __init__(self,rr,mask):
        self.mask=mask;self.count=int(mask.sum())
        f=np.array([r['family']for r in rr])
        a=np.array([(f==k)[:,None]&mask for k in sorted(set(f[mask.any(1)]))])
        self.n=len(a)
        if self.n:
            self.coef=a/a.sum((1,2))[:,None,None]
            self.b=np.random.default_rng(4625).multinomial(self.n,np.full(self.n,1/self.n),size=8000)
    def agg(self,x):
        return np.einsum('jkl,kl->j',self.coef,x)
    def ratio(self,x,y):
        if not self.n:return None
        u=self.agg(x);v=self.agg(y)
        if not v.sum():return None
        limits=np.quantile((self.b@u)/(self.b@v),[.025,.975])
        return [float(u.sum()/v.sum()),*limits.tolist()]
    def mean(self,x):return self.ratio(x,np.ones_like(x))
def groups(rr,ok):
    on=np.ones((len(rr),2),bool)
    eq=(np.array([r['lens']for r in rr])[:,::2]==np.array([r['lens']for r in rr])[:,1::2])
    same=np.array([r['same']for r in rr])[:,None]
    return {k:Group(rr,m) for k,m in dict(all=on,latin=on&[True,False],common=on&[False,True],eligible=on&ok[:,None],equal=eq,bothEq=on&eq.all(1)[:,None],different=on&~same,congeneric=on&same).items()}
def diagnostics(u,ghat,g):
    # shape arms x pairs x name classes x vector
    h=u-u[:1];err=sq(h);base=sq(u[0])
    table={}
    rescue=err[7]
    for i,mode in enumerate(arms):
        table[mode]=t0={}
        t0['relative']=np.sqrt(g.ratio(err[i],base)).tolist()
        t0['retain']=g.ratio(dot(u[i],u[0]),base)
        if i>=8:t0['recover']=g.ratio(rescue-err[i],rescue)
        if ghat is not None and i!=8:
            truth=h[i]if i else u[0]
            phat=ghat[i]-ghat[0]if i else ghat[0]
            t0['forecast']=g.ratio(sq(truth)-sq(truth-phat),sq(truth))
            t0['cos']=g.mean(cosine(truth,phat))
    for i in [7,10,11,12]:
        table['alias'][arms[i]]=g.ratio(err[i]-err[9],rescue)
    for i,a,b in [(5,1,2),(6,3,4),(7,5,6)]:
        table[arms[i]]['interactionVsJoint']=np.sqrt(g.ratio(sq(h[i]-h[a]-h[b]),err[i])).tolist()
    table['cross']=g.mean(np.repeat(cosine(u[0,:,0],u[0,:,1])[:,None],2,1))
    return table
def main():
    check_write(Y,1<<25)
    rr=read(Y/'design.json')['test'];n=len(rr)
    q=valid25('test1');train=valid25('fit2')
    assert read(q/'audit.json')['lock']==read(Y/'lock.json')
    assert read(Y/'lock.json')['file']==sha(Y/'forecast.npz')
    obs=np.load(q/'y.npy').astype(float)
    ok=(obs[0].argmax(-1)==9).all(1)
    gs=groups(rr,ok)
    d=np.load(q/'d.npy',mmap_mode='r')
    f=np.load(Y/'forecast.npz')
    pd=f['predD']
    full=np.load(train/'d.npy',mmap_mode='r')
    summary=dict(hit=(obs.argmax(-1)==9).sum((1,2)).tolist(),n={k:[g.n,g.count]for k,g in gs.items()},scores={},routes={})
    print(summary['n'],summary['hit'])
    store0={'ok':ok}
    for tag,sl in [('prefix',slice(0,9)),('query',slice(9,15)),('logits',None),('margin',None)]:
        if sl is not None:
            u=pair(d[:,:,:,sl]).reshape(len(arms),n,2,-1)
            phat=pd[:,:,sl].reshape(len(arms),n,2,-1)
            trainY=pair(full[:1,:,:,sl])[0].reshape(2*len(full[0]),-1)
        else:
            u=pair(obs-obs.mean(-1,keepdims=True)).reshape(len(arms),n,2,11)
            phat=f['pred11'].reshape(len(arms),n,2,11)
            raw=np.load(train/'y.npy').astype(float)
            trainY=pair(raw-raw.mean(-1,keepdims=True))[0]
            if tag=='margin':
                u=u[:,:,:,1:2]-u[:,:,:,9:10];phat=phat[:,:,:,1:2]-phat[:,:,:,9:10]
                trainY=trainY[:,1:2]-trainY[:,9:10]
        assert np.isfinite(u).all() and np.isfinite(phat).all()
        if tag=='logits':store0.update(real11=u,hat11=phat)
        store0[tag+'_change']=sq(u-u[:1])
        store0[tag+'_base']=sq(u[0])
        store0[tag+'_retained']=dot(u,np.broadcast_to(u[0],u.shape))
        loss={'zero':sq(u[0])}
        for key in ['length','form','hs0','hs8','name14','tail14','hs14','sameFitSwap','sameInput']:
            w=f['hs14' if key=='sameInput' else key]
            if key not in ('sameFitSwap','sameInput'):w=w[np.arange(2*n)^1][:,np.arange(len(trainY))^1]
            pred=(w.astype('f')@trainY).reshape(n,2,-1)
            if key=='hs14':assert abs(pred-phat[0]).max()<.0001
            loss[key]=sq(u[0]-pred)
            store0[tag+'_'+key]=loss[key]
        t1=summary['scores'][tag]={};t2=summary['routes'][tag]={}
        for k,g in gs.items():
            if not g.n:continue
            t1[k]=dict(gain={a:g.ratio(loss['zero']-v,loss['zero'])for a,v in loss.items()},
                over={a:g.ratio(loss[a]-loss['hs14'],loss['zero'])for a in ['hs0','form','sameFitSwap']})
            t2[k]=diagnostics(u,phat,g)
        print(tag,t1['all']['gain']['hs14'],t2['all']['alias']['recover'],flush=True)
    np.savez(Y/'record.npz',**store0)
    write(Y/'summary.json',summary)
if __name__=='__main__':main()
