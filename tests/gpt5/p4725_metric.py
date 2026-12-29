"""Post-hoc. Resolve cancellation in the observed d/perp plane under the local output metric."""
from p4725_score import *
def metric(tag,group='fresh',form='n'):
    d=R/tag
    ids=[i for i,v in enumerate(read(R/f'{tag}.json')['records'])if v['group']==group and v['form']==form]
    y=np.load(d/'scores.npy').astype(float)[:,ids]
    h=np.load(d/'trace.npy')[-4,ids].astype(float)
    out=[]
    for q,cols in enumerate(ranges25):
        g,u,L,c,ga=h[:,:,q,:5].transpose(2,0,1)[:,:,None,:]
        p=g*ga/L
        b=g*np.sqrt(np.maximum(1-ga**2,0))/L
        a=center(np.take(y[...,q,:],cols,axis=-1))
        E,F=(a[6]-a[7])/2,(a[8]-a[9])/2
        dot=lambda v,w:(v*w).sum(-1)
        ee,ff,ef=dot(E,E),dot(F,F),dot(E,F)
        gt,ut=a[22]-a[1],a[21]-a[1]
        denom=(dot(gt,gt)+dot(ut,ut)).sum((0,1))
        terms=np.stack([-2*(p*(1-p)-b*b)*ee,2*b*b*(ff-ee),-2*b*(1-2*p)*ef,-2*dot(gt,ut)],-1)
        v=(terms.sum((0,1))/denom[:,None]).mean(0)
        # independent expansion. Matrix-free evaluation in FP64.
        e0=p[...,None]*E+b[...,None]*F
        e1=(1-p[...,None])*E-b[...,None]*F
        assert np.max(abs(terms[...,:3].sum(-1)+2*dot(e0,e1)))<1e-8
        err=((dot(e0-gt,e0-gt)+dot(e1-ut,e1-ut)).sum((0,1))/denom).mean()
        w=weights(len(ids))
        den=w@(dot(gt,gt)+dot(ut,ut)).sum(1)
        boot=((w@terms.sum(1).reshape(len(ids),-1)).reshape(-1,2,4)/den[...,None]).mean(1)
        out.append(dict(isotropic=v[0],gain=v[1],cross=v[2],error=v[3]-v[:3].sum(),actual=v[3],vectorError=err,interval=ci(v,boot,12)))
    print(tag,group,form,np.round([m['interval'][1]for m in out],4))
    write(d/f'metric_{group}_{form}.json',serialize(out))
if __name__=='__main__':
    for tag in MODELS:metric(tag);metric(tag,'bridge');metric(tag,'fresh','alias')

