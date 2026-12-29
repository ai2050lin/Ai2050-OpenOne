"""Descriptive overlap, group sensitivity and fixed forecast permutation controls."""
from p4714_score import *

def tokens(d):
    pieces=[set(x['ids'][j-42]for j in (4,5,14,15))for x in d['main'][::24 if 'bridge' in d else 8]]
    tr=set.union(*pieces[:NF]);x=pieces[NF:]
    count=np.array([len(u&tr) for u in x])
    matched=np.array([len(x[i]&x[i^1])for i in range(NT)])
    con=np.eye(NT,dtype=bool)
    for i,a in enumerate(x):
        for j,b in enumerate(x):
            con[i,j]=not a.isdisjoint(b)
    for i in range(NT):con|=con[:,i,None]&con[None,i,:]
    _,index=np.unique(con,return_inverse=True,axis=0)
    return count,matched,index.ravel()
def robust(tag,folder=R):
    count,matched,cc=tokens(read(folder/(tag+'.json')))
    root=folder/tag[0];y=dict(np.load(root/'test.npz'))
    v=np.load(root/'forecast.npz')['pred']
    rng=np.random.default_rng(4714)
    perm=np.stack([rng.permutation(NT)for j in range(4000)])
    out=dict(trainTokenOverlap=count.tolist(),neighborOverlap=matched.tolist(),componentSizes=np.bincount(cc).tolist(),
             components=cc.tolist(),frequencies=np.bincount(count,minlength=5).tolist(),scores={},rescue={})
    yhat=effects(y)
    for key in ('full','onTop','feedback','SPQ'):
        j=list(yhat).index(key)
        obs=yhat[key].reshape(NT,-1)
        def sub(z):return z-z.mean(0)
        def score(a,b):
            return float(1-(sub(a-b)**2).sum()/(sub(a)**2).sum())
        z={}
        for i,name in enumerate(('name','e0','h8','h14')):
            m=v[i,:,:,j].reshape(NT,-1)
            a=sub(obs);b=sub(m);dots=a@b.T
            null=dots[np.arange(NT)[None],perm].sum(1)
            val={'actual':score(obs,m),'permP':float((1+np.sum(null>=np.trace(dots)))/4001),
                 'cos':float(np.trace(dots)/np.sqrt((a*a).sum()*(b*b).sum())),
                 'ratio':float(np.sqrt((b*b).sum()/(a*a).sum()))}
            for label,sel in [('new',count==0),('seen',count>0),('low',count<=1),('high',count>1)]:
                val[label]=[int(sel.sum()),score(obs[sel],m[sel])if sel.sum()>=2 else None]
            jk=[score(np.delete(obs,j,0),np.delete(m,j,0))for j in range(NT)]
            val['deleteOne']=[min(jk),max(jk)]
            if len(np.unique(cc))>2:
                w=boot(cc.max()+1)[:,cc]
                def spread(x):
                    mat=x@x.T
                    return w@mat.diagonal()-((w@mat)*w).sum(1)/w.sum(1)
                val['componentCI']=ci(1-spread(obs-m)/spread(obs))
            z[name]=val
        out['scores'][key]=z
    for label,sel in [('clean',matched==0),('shared',matched>0)]:
        def en(k):
            v=centered(y[k])-centered(y['000'])
            return groupnorm(v.reshape(NT,-1))[sel].sum()
        out['rescue'][label]=[int(sel.sum()//2),{k:float(1-en(k)/en('mid')) for k in ['peer','noise']}if sel.any()else None]
    write(folder/(tag+'_robust.json'),out)
    print(tag,out['frequencies'],sorted(out['componentSizes'],reverse=True),out['rescue'])
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:robust(tag)
