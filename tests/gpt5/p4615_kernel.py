from p4609_score import ci,f
from p4609_panel import *
import numpy as np
T=P/'p4615'
def solve(tag,g,a):
    doc=read(R/(tag+'.json'))
    m=np.load(R/g/'predict.npz')
    base=np.load(R/g/'base.npy')
    ed=np.load(R/a/'edit.npz')['after']
    G=m['metrics'][:,0].astype(float)
    ix=np.array(f)
    z=np.eye(16)[ix]
    h=(z[0]-z[1])/2;u=(z[0]+z[1])/2
    cross=h@G@h.T
    shared=u@G@u.T
    mixed=u@G@h.T
    def cos(x):
        d=x.diagonal(axis1=-2,axis2=-1)**.5
        return x/d[...,None,:]/d[...,None]
    ch=cos(cross);cu=cos(shared)
    assert np.isfinite(ch).all() and abs(ch).max()<1.001
    assert len(set(v['family']for v in doc['pairs']))==32
    out=[];ok=[]
    for i,p in enumerate(doc['pairs']):
        for k in range(2):
            assert [(x['id'],x['form'],x['q'])for x in [doc['rows'][i*16+j]for j in f[k]]]==[(p['ab'][k]['id'],j,q)for j in range(2)for q in [0,1,3]]
        ok.append((base[i,0,ix].argmax(-1)==p['gold']).all())
        n=p['new']
        def mar(x):
            x=x.astype(float)
            return x[...,n]-np.delete(x,n,axis=-1).max(-1)
        change=mar(ed[i,:4])-mar(base[i])[:,None]
        out.append(np.stack([(change[:,k,ix[k]]-change[:,k,ix[1-k]])/2 for k in range(2)],1))
    obs=np.stack(out)
    scale=6/G[:,:,[0,6],[0,6]]
    diff=cross[:,:,None,0]*scale[...,None]
    sharedpart=mixed[:,:,None,0]*np.array([1,-1])[:,None]*scale[...,None]
    pred=diff+sharedpart
    ref=m['pred'].astype(float)
    ref=np.stack([(ref[:,:,k,ix[k]]-ref[:,:,k,ix[1-k]])/2 for k in range(2)],2)
    err=float(abs(pred-ref).max());assert err<.002,err
    ok=np.array(ok)
    np.savez(T/(tag+'_kernel.npz'),T=cross,U=shared,M=mixed,cos=ch,cosU=cu,actual=obs,difference=diff,mix=sharedpart,pred=pred,eligible=ok)
    result={'maxerr':err,'eligible':int(ok.sum())}
    for arm in range(4):
        for group,use in [('all',np.ones(32,bool)),('pass',ok)]:
            if use.sum()<2:continue
            def two(x):return x[use,arm,0][:,[4,5]].mean(-1)
            same=ch[use,arm,0][:,[1,2]].mean(-1)
            y=obs[use,arm][:,:,[4,5]]
            def loss(x):return ((x-y)**2).mean((1,2))
            zero=loss(0)
            dd,mm,pp=[x[use,arm][:,:,[4,5]]for x in (diff,sharedpart,pred)]
            red=ci(zero-loss(pp))
            result[str(arm)+group]=dict(N=len(y),same=ci(same),alias=ci(two(ch)),common=ci(two(cu)),gap=ci(same-two(ch)),positive=int((two(ch)>0).sum()),true=ci(y.mean((1,2))),pred=ci(pp.mean((1,2))),rms=[float(loss(x).mean()**.5)for x in [0,dd,mm,pp]],gain=red,addT=ci(loss(mm)-loss(pp)),addM=ci(loss(dd)-loss(pp)),sign=float(((pp.mean(-1)*y.mean(-1))>0).mean()))
    print(tag,result['0all'])
    return result
if __name__=='__main__':
    check_write(T,1<<23)
    write(T/'kernel.json',{k:solve(k,g,a)for k,g,a in [('qwen','qg2','qa1'),('glm','gg1','ga1')]})
