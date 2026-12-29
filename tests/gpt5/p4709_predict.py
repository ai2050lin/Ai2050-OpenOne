from p4709_panel import *
def getlabels(tag):
    e=np.load(prev08/tag[0]/'endpoints.npz')
    return center(np.concatenate([e['exact'],e['base'][256:]]).astype(float))
def fit(h,y):
    n=len(y)
    a=h[:,:n]+.05*np.eye(n)
    mat=np.ones((n+1,n+1));mat[0,0]=0
    mat[1:,1:]=a
    b=np.linalg.solve(mat,np.vstack([np.zeros((1,11)),y]))
    return b[0]+h[:,n:].T@b[1:]
def initial(x,k,tag,folder):
    # Batch = old training 576, primary 384, verb control 384, name control 576
    import torch as t
    def gram(h):
        v=t.nn.functional.normalize(h,dim=-1).transpose(0,1)
        return (v[:,:576]@v.transpose(1,2)).mean(0).cpu().numpy().astype(float)
    # All positions are observable, no pointer labels or calibration responses.
    a=gram(x[:,-25:-23]);b=gram(x[:,-17:-15]);m=gram(x[:,-33:-31])
    name=(m+a+b)/3
    ctx=gram(x[:,-14:]);tail=gram(x[:,-1:]);diff=gram(x[:,-25:-23]-x[:,-17:-15])
    q=gram(x[:,-11:-4])
    np.savez(folder/f'grams{k}.npz',name=name,ctx=ctx,tail=tail,diff=diff,q=q)
    y=getlabels(tag)
    joint=(name+ctx+tail+diff+q)/5
    return {'plain'+str(k):fit((name+ctx)/2,y),'full'+str(k):fit(joint+joint**2,y),'last'+str(k):fit(tail,y)}
def lock(folder,fn,arr,others):
    assert all(np.isfinite(v).all()for v in arr.values())
    out=folder/(fn+'.npz')
    np.savez(out,**arr)
    write(folder/(fn+'.json'),{f.name:sha(f)for f in [out,*others]})
def design(points):
    a,b=np.asarray(points).T
    add=np.stack([a**0,a,b],1)
    return dict(plane=add,bilinear=np.column_stack((add,a*b)),addQuad=np.column_stack((add,a*a,b*b)),
        quadratic=np.column_stack((add,a*b,a*a,b*b)))
def curves(raw):
    # Use only 9 calibration doses per recipient. No held-out forward calls.
    y=center(raw.astype(float))
    v=y.reshape(3,3,*y.shape[1:])
    x=design(anchor);q=design(hold)
    out={k:(q[k]@np.linalg.pinv(g)@y.reshape(9,-1)).reshape(len(hold),*y.shape[1:])for k,g in x.items()}
    out['constant']=np.repeat(y[:1],len(hold),axis=0)
    def local(x):
        s=np.zeros(3);i=int(x>.5);s[i+1]=2*x-i;s[i]=1-s[i+1];return s
    def poly(x):return np.array([2*(x-.5)*(x-1),4*x*(1-x),2*x*(x-.5)])
    for key,fun in [('local',local),('tensor',poly)]:
        weights=np.stack([np.outer(fun(a),fun(b)).ravel() for a,b in hold])
        out[key]=(weights@y.reshape(9,-1)).reshape(len(hold),*y.shape[1:])
    # Single saturating competition coordinate + colour-specific intercept and scale.
    def sig(points):
        s=np.asarray(points)
        return np.stack([np.tanh(rate*(s[:,0]*w+s[:,1]*(1-w)-mid))for w,mid,rate in product(np.linspace(0,1,11),[.25,.5,.75],[1,2,4,8])])
    u=sig(anchor);avg=u.mean(1,keepdims=True);u-=avg
    ulen=np.linalg.norm(u,axis=1,keepdims=True)
    u/=ulen
    proj=(u@y.reshape(9,-1)).reshape(len(u),*y.shape[1:])
    best=np.sum(proj*proj,-1).argmax(0)
    out['saturated']=y.mean(0)[None]+((sig(hold)-avg)/ulen)[best].T[:,:,None]*proj[best,np.arange(y.shape[1])][None]
    return out,best
