"""P4727. Bootstrap whole object pairs. Odd endpoint projections, no factor labels for scoring."""
from p4727_basis import *
words=[*range(11),13,14,15,16]
def center(x):return x-x.mean(-1,keepdims=True)
def sq(x):return (x*x).sum(-1)
def cos(x,y):return (x*y).sum(-1)/(np.sqrt(sq(x)*sq(y))+1e-25)
def native(x):return x.reshape(*x.shape[:-2],250,2,2,2,17)
def odd(x):
    return np.moveaxis(native((x[1::2]-x[2::2])*.5),0,-2)[...,words]
def boot(n):
    return np.random.default_rng(4727).multinomial(n,np.ones(n)/n,20000).astype(float)
def ci(x,k=3):
    return np.stack([x[0],*np.quantile(x[1:],[.025/k,1-.025/k],axis=0)],-1)
def pool(w,x):
    return (w@x.reshape(len(x),-1)).reshape(len(w),*x.shape[1:])
def gain(e):
    return (e[...,1]-e[...,0])/(e.sum(-1)+1e-30)
def delta(e):return np.diff(gain(e),axis=-2).squeeze(-2)
def measures(v):
    return sq(center(v)).sum(1).reshape(len(v),2,-1,2)
def summarize(z):
    if isinstance(z,dict):return {k:summarize(v) for k,v in z.items()}
    if isinstance(z,(tuple,list)):return [summarize(v)for v in z]
    if hasattr(z,'tolist'):return z.tolist()
    return z
def shap(y):
    # y index is mask of disabled components
    result=[]
    for p in itertools.permutations([0,1,2]):
        state=7;row=[None]*3
        for j in p:
            new=state^(1<<j);row[j]=y[...,new]-y[...,state];state=new
        result.append(np.stack(row,-1))
    return np.mean(result,axis=0)
def assess(d):
    geo=np.load(d/'source.npz')
    stages=np.load(d/'stages.npy').astype(float)
    jn=np.load(d/'joint.npy').astype(float)
    base=native(np.load(d/'base.npy')[:2000].astype(float))
    ab=native(np.load(d/'ablation.npy').astype(float))
    lens=native(np.load(d/'lens.npy').astype(float))
    vals=odd(stages[-1,:41])
    sets={'old':slice(122),'fresh':slice(122,None)}
    result={};raw=[]
    for group,sl in sets.items():
        a=geo['singular'][sl]
        n=len(a);w=np.vstack([np.ones(n),boot(n)])
        g=dict(angleMedian=np.median(geo['angles'][sl],0),sigmaMin=a[:,1].min(),sigmaMedian=np.median(a[:,1]),orientationMedian=np.median(np.rad2deg(np.arccos(geo['orientation'][sl,0,0].clip(-1,1)))),reflections=int((np.linalg.det(geo['orientation'][sl])<0).sum()))
        result[group]=dict(geometry=g)
        for f,key in enumerate(['latin','alias']):
            v=vals[sl,f]
            e=measures(v)
            y=pool(w,e);M=delta(y)
            T=M[:,0]-M[:,1];A=(M[:,0]-M[:,2]+M[:,3]-M[:,1])/2
            test=ci(np.stack([T,A,T-A],1))
            st=np.stack([delta(measures(odd(x[:9])[sl,f]).sum(0))for x in stages])
            path=np.stack([measures(odd(x)[sl,f])for x in jn],2)
            # [pairs,q,mask,source,axis]
            mat=delta(pool(w,path).swapaxes(1,2))
            S=mat[...,0];joint=S-mat[...,1]
            dynamics={}
            for k,z in [('S',S),('T',joint)]:
                add=shap(z)
                assert np.max(abs(add.sum(-1)-(z[:,0]-z[:,7])))<1e-10
                dynamics[k]=dict(mask=ci(z,8),shap=ci(add),interaction=ci(z[:,0]-z[:,1]-z[:,2]+z[:,3]),triple=ci(z[:,0]-z[:,1]-z[:,2]-z[:,4]+z[:,3]+z[:,5]+z[:,6]-z[:,7]))
            z=v[...,:2,:]
            ec=measures(z[...,:11])[:,:,0];es=measures(z[...,11:])[:,:,0]
            pieces=np.stack([ec,es,e[:,:,0]-ec-es],1)
            z0=pool(w,pieces)
            contrib=((z0[...,1]-z0[...,0])/y[:,None,:,0,:].sum(-1))
            contrib=contrib[:,:,1]-contrib[:,:,0]
            assert abs(contrib.sum(-1)-M[:,0]).max()<1e-8
            attr=dict(part=ci(contrib),within=ci(np.diff(gain(z0[:,:2].sum(1)))[:,0]),color=ci(np.diff(gain(z0[:,0]))[:,0]),season=ci(np.diff(gain(z0[:,1]))[:,0]))
            # Ablation of the natural individual differences in attention / MLP outputs
            diff=lambda a:center((a[...,sl,f,0,0,:11]-a[...,sl,f,1,0,:11])*.5)
            orig=diff(base);ko=diff(ab);ll=diff(lens)
            orig2=pool(w,sq(orig))
            remove=pool(w,sq(ko).T)
            impact=pool(w,((orig-ko)*orig).sum(-1).T)/orig2[:,None]

            ratio=remove/orig2[:,None]
            gl=dict(projectionLost=ci(impact,8),energyLeft=ci(ratio,8),individualRMS=np.sqrt(sq(ll).mean(-1)/11),lensCos=cos(ll,orig).mean(-1),rmse=np.sqrt(sq(orig).mean()/11))
            jointAlias=cos(orig,center((base[sl,1-f,0,0,:11]-base[sl,1-f,1,0,:11])*.5))
            gl['aliasCos']=ci((w@jointAlias)/n)
            r=dict(effects=ci(M,10),test=test,sourceCI=ci(M[:,:2],2),g=gain(y[0]),dynamics=dynamics,attr=attr,natural=gl,stages=st,positive=int((delta(e)[:,0]>delta(e)[:,1]).sum()))
            result[group][key]=r
            for i,(hi,ea)in enumerate(zip(delta(e),e)):
                raw.append([group,key,i+(122 if group=='fresh'else 0),*hi,*(ea.flatten())])
    with (d/'pairs.csv').open('w',newline='')as f:
        wr=csv.writer(f);wr.writerow(['group','form','pair',*names,*[f'{q}_{k}_{i}'for q in ('color','season')for k in names for i in ('E','F')]])
        wr.writerows(raw)
    prior=np.load(R/f'{d.name}_prior.npz')
    v=center(vals[:122].reshape(122,8,20,15).transpose(0,2,1,3))
    pred=center(prior['pred'].reshape(122,16,8,17)[...,words])
    def err(x,y):return ((x-y)**2).sum()/(y**2).sum()
    result['predict']={}
    for name,ix in [('replay',slice(4)),('transport',slice(4,8)),('rotate',slice(8,12)),('mix',slice(12,16))]:
        y=v[:,ix];x=pred[:,ix]
        result['predict'][name]=dict(direction=err(x,y),energy=err(sq(x),sq(y)),diagonal=err(prior['diagonal'][:,ix],sq(y)),meanCos=cos(x,y).mean())
    write(d/'score.json',summarize(result))
    r=result['fresh']['latin']
    print(d.name,result['fresh']['geometry'],r['test'],r['sourceCI'],r['dynamics']['T']['shap'],r['attr'],r['natural']['projectionLost'],result['predict']['mix'])
if __name__=='__main__':
    check_write(R,1<<29)
    for tag in sys.argv[1:]or MODELS:assess(R/tag)
