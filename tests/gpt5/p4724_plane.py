"""Exploratory interpolation using measured final responses; NEVER an early forecast."""
from p4724_score import *
def local(tag):
    p=R/tag;d=read(R/f'{tag}.json')
    ds,sel=subsets(tag,d);m=sel['latin']
    y=np.load(p/'test.npy').astype(float)[:,m]
    x=np.load(p/'test_paths.npz')
    g,u,v=[x[k][m].astype(float)for k in ('G','U','d')]
    e=unit(v);f=unit(g-e*(e*g).sum(-1,keepdims=True))
    dot=lambda x,y:(x*y).sum(-1)
    response=lambda i:(y[i]-y[i+1])*.5
    w=target([r for r,b in zip(ds,m)if b],y)
    out={}
    for name,z,ix in [('G',g,2),('U',u,4)]:
        a=dot(unit(z),e);b=dot(unit(z),f)
        res=float(np.linalg.norm(unit(z)-a[...,None]*e-b[...,None]*f)/np.linalg.norm(unit(z)))
        assert res<.0001
        # Both signed basis responses use the SAME target step and midpoint.
        along=a[:,None,:,:,None]*response(6)
        transverse=b[:,None,:,:,None]*response(8)
        measured=response(ix)
        result={}
        for key,pred in [('along_only',along),('both',along+transverse)]:
            errors=[]
            for q,(l,h)in enumerate(limits):
                xq=center(measured[...,q,l:h])
                error=center(measured[...,q,l:h]-pred[...,q,l:h])
                errors.append(1-np.sum(error**2,(0,1,3))/np.sum(xq**2,(0,1,3)))
            true=(measured*w).sum(-1);pr=(pred*w).sum(-1)
            result[key]=dict(fit=float(np.mean(errors)),by_task=np.stack(errors).tolist(),sign=float((true*pr>0).mean()),rmse=float(np.sqrt(np.mean((true-pr)**2))))
        out[name]=dict(residue=res,mean_coeff=[float(a.mean()),float(b.mean())],**result)
    write(p/'plane.json',out)
    print(tag,out)
if __name__=='__main__':
    for t in sys.argv[1:] or MODELS:local(t)
