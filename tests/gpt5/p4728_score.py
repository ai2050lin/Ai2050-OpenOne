"""Paired four-plant resampling. Do not pool template replicates as independent samples."""
from p4728_forecast import *
from p4727_score import summarize,ci
groups=read(R/'groups.json')
methods=['constant','relation','lex','h0','h8','h14','dist0','dist8','dist14','sci0','sci8','sci14']
def W(n):
    return np.vstack([np.ones(n),np.random.default_rng(4728).multinomial(n,np.ones(n)/n,20000)]).astype(float)/n
def project(v):return v[...,0]/np.maximum(v[...,1],1e-20)
def actual(tag,fmt):
    d=R/tag
    idx=np.asarray(read(R/f'{tag}.json')['indices']).reshape(2,-1)[fmt]
    raw=np.load(d/f'stages{fmt}.npy').astype(float)[-1]
    off=np.load(d/f'off{fmt}.npy').astype(float)
    length=np.load(d/f'source{fmt}.npz')['length'].astype(float)
    return metrics(raw,off[:9],off[9],np.load(d/'base.npy')[idx].astype(float),length)
def group(y):return y.reshape(128,4,*y.shape[1:])
def rotation(x):
    # AB,CD versus AD,CB. After indexing, same recipients A B C D in both conditions.
    x=x.transpose(0,1,3,2,4,5,6)
    left=x[:,:2].reshape(128,4,2,2,4,4)
    right=x[:,2:].reshape(128,4,2,2,4,4)[:,[0,3,2,1]]
    return right-left
def split28(y):
    H=group(y['H']);L=group(y['logScale'])
    vals=dict(H=H,raw=H*np.exp(L)[...,None,None],log=L,side=(H[:,:,:,0]-H[:,:,:,1])/2,ref=rotation(H),shared=H.mean(3),same=H[:,:2],cross=H[:,2:],alias=H[:,:,1],latin=H[:,:,0])
    vals.update({k:group(y['roles'])[...,i]for i,k in enumerate(['T','Tdrop','projection','attr'])})
    return vals
def mse(x):
    if x.shape[-2:]==(4,4)and x.ndim>=5:x=(x*x).sum((-1,-2))
    else:x=x*x
    return x.reshape(128,-1).mean(1)
def score(tag):
    d=R/tag;w=W(128);result={}
    pre=read(d/'prediction.json')
    assert pre['hashes']['forecast.npz']==sha(d/'forecast.npz')
    pred=dict(np.load(d/'forecast.npz'));assert all(np.isfinite(x).all()for x in pred.values())
    errors={}
    for fmt,style in enumerate(['reported','typical']):
        y=actual(tag,fmt)
        np.savez(d/f'target{fmt}.npz',**y)
        v=split28(y);tab={k:{}for k in v}
        for m in methods:
            p=split28({k:pred[m+'_'+k][fmt*512:(fmt+1)*512]for k in ['H','logScale','roles']})
            for k in v:tab[k][m]=mse(p[k]-v[k])
        obj={}
        for k,h in tab.items():
            h['zero']=mse(v[k])
            mat=np.column_stack(list(h.values()))
            errors[style+'_'+k]=mat
            boot=w@mat
            j=methods.index('h14')
            eff=1-boot[:,j:j+1]/np.maximum(boot,1e-30)
            obj[k]=dict(rms=dict(zip(h,np.sqrt(boot[0]))),gain14=dict(zip(h,ci(eff))),wins14=dict(zip(h,(mat>mat[:,j:j+1]).sum(0))))
        z=group(y['roles'])
        num=group(y['projection'])
        for r,ix in [('same',slice(2)),('cross',slice(2,4)),('both',slice(4))]:
            cur=z[:,ix].mean(1)
            obs=(w@cur.reshape(128,-1)).reshape(-1,2,4)
            ab=(w@num[:,ix].sum(1).reshape(128,-1)).reshape(-1,2,2)
            obj['role_'+r]=dict(mean=ci(obs),naturalLoss=ci(project(ab)))
        z=(z[:,2:].mean(1)-z[:,:2].mean(1))
        obj['crossMinusSame']=ci((w@z.reshape(128,-1)).reshape(-1,2,4))
        result[style]=obj
        print(tag,style)
        for k in ['H','raw','log','side','ref','Tdrop','projection','attr']:
            a=obj[k];print(k,np.round(list(a['rms'].values())[:6],6),np.round(a['gain14']['h0'],4),np.round(a['gain14']['constant'],4))
    write(d/'score.json',summarize(result));np.savez(d/'errors.npz',names=methods+['zero'],**errors)
if __name__=='__main__':
    check_write(R,2<<30)
    for tag in sys.argv[1:]or MODELS:score(tag)
