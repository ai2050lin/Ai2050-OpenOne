"""Exploratory: pairwise functional angles in an output metric, rather than token likelihood alone."""
from p4761_score import *
def cos(x):return dot(unit(x[:,0]),unit(x[:,1]))
def gram(x):return x@x.transpose(0,2,1)
def contrast(x,small):
    plus,minus=(23,25)if small else (18,21)
    return ((x[plus:plus+2]-x[minus:minus+2])/(.2 if small else 2)).swapaxes(0,1).reshape(N,2,-1)
def explore(k):
    f,lp,m,first=arrays(k)
    # Distinct teacher-forced readouts. Suppress the terminal period and the first common token.
    valid=f['mask'].reshape(N,2,-1).copy()
    for a in valid.reshape(N*2,-1):a[a.sum()-1]=False
    same=f['tokens'][::2,0]==f['tokens'][1::2,0]
    valid[same,:,0]=False
    e=np.load(R/k/'edits.npz')['basis'][1:3].astype(float).transpose(1,0,2)
    ls=read(R/k/'audit.json')['points']
    results={};bundle={'gramInput':gram(e)}
    def angle(name,x):
        a,b=contrast(x,True),contrast(x,False)
        bundle[name+'Small']=gram(a);bundle[name+'Full']=gram(b)
        c,d,i=cos(a),cos(b),cos(e)
        assert np.isfinite(d).all()
        results[name]={}
        for part,sl in [('new',slice(64)),('old',slice(64,96))]:
            def conf(x):return ci(x[sl].reshape(-1,2))
            # Removing an isotropic gain uses the normalized Gram, not row-wise cosine.
            trace=lambda z:np.trace(z,axis1=1,axis2=2)[:,None,None]
            wn=lambda z:z/np.maximum(trace(z),1e-25)
            g,v,w=map(lambda x:wn(gram(x)),[a,b,e])
            se=lambda a,b:((a-b)**2).sum((1,2))
            results[name][part]=dict(input=conf(i),small=conf(c),full=conf(d),rotation=conf(d-i),
                E_gain=conf(se(w,v)-se(g,v)),cosGain=conf((i-d)**2-(c-d)**2),
                sameSigned=conf((np.sign(c)==np.sign(d)).astype(float)))
    for l in ls[4:]:
        h=np.load(R/k/f'h{l}.npy',mmap_mode='r')
        for loc,j in [('word',0),('last',1)]:angle('h'+str(l)+'_'+loc,h[:,:,j].astype(float))
    angle('phrase',lp);angle('trim',lp*valid)
    np.savez(R/(k+'_geometry.npz'),**bundle)
    return results
if __name__=='__main__':
    write(R/'geometry.json',{k:explore(k)for k in MODELS})
