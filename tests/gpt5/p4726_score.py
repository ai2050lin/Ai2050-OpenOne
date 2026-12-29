"""P4726. Pairwise bootstrap, grouped contrasts and controls. Inputs frozen before GPU run."""
from p4726_predict import *
from p4725_score import serialize,center,margins
pairs=read(R/'pairs.json')
gen={u['n'].split()[0]for p in read(prev/'pairs.json')for u in p['pair']}
groups=dict(within=np.arange(122),new=np.arange(122,192),exclude=np.array([i for i in range(122) if pairs[i]['pair'][0]['n'].split()[0]not in gen]))
words=list(range(11))+list(range(13,17))
def bounds(y,x,k=3):
    return np.stack([y,*np.quantile(x,[.025/k,1-.025/k],axis=0)],-1)
def weights(n):
    return np.random.default_rng(4726).multinomial(n,np.ones(n)/n,20000).astype(float)
def reshape(x):
    return x.reshape(len(x),len(pairs),2,2,2,2,17)
def response(x,cols=words,j=1):
    a=center(np.take(reshape(x)[j:j+4],cols,axis=-1))
    return (a[::2]-a[1::2])*.5
def energy(v):
    # Pair x name type x question x direction
    return np.moveaxis((v**2).sum((3,4,6)),0,-1)
def metric(e):
    return (e[...,1]-e[...,0])/(e.sum(-1)+1e-30)
def contrast(e):
    g=metric(e)
    return g[...,1]-g[...,0]
def norm2(a):return (a*a).sum(-1)
def main_effect(tag):
    d=R/tag;st=np.load(d/'stages.npy').astype(float)
    raw={k:v.astype(float) for k,v in np.load(d/'clamps.npz').items()}
    levels={f'L{i}':x[0] for i,x in enumerate(st)}
    levels.update({f'fixedNorm{i}':x[1]for i,x in enumerate(st)})
    levels.update(raw)
    data={k:energy(response(x)) for k,x in levels.items()}
    for label,cols in [('season',[13,14,15,16]),('color',list(range(11))),('all',words)]:
        for i,x in enumerate(st):
            data[f'{label}S{i}']=energy(response(x[0],cols))
            data[f'{label}C{i}']=energy(response(x[0],cols,5))
    fixed=st[-1,0];v=response(fixed)
    data['pairAvg']=energy(v.mean(3,keepdims=True))
    data['individual']=energy((v[:,:, :,0:1]-v[:,:,:,1:2])/2)
    for j in range(2):
        data['frame'+str(j)]=energy(v[:,:,:,:,j:j+1])
    data['random']=energy(np.stack([v[0],response(fixed,words,9)[0]]))
    D=read(R/f'{tag}.json')['model']['blocks']
    results={}
    for group,sel in groups.items():
        out={};n=len(sel);w=weights(n)
        for a,name in enumerate(['latin','alias']):
            keys=list(data)
            z=np.stack([m[sel,a]for m in data.values()],1)
            obs=z.sum(0);delta=contrast(obs)
            b=(w@z.reshape(n,-1)).reshape(-1,len(keys),2,2)
            draws=contrast(b)
            pos=keys.index('L3')
            effects=delta[pos]-delta
            diff=draws[:,pos,None]-draws
            # separate simultaneous family for six branch ablations on three models
            c=bounds(delta,draws)
            intervals=bounds(effects,diff,18)
            modes={}
            for i,k in enumerate(keys):
                modes[k]=dict(energy=obs[i],g=metric(obs[i]),contrast=c[i],fullMinusClamp=intervals[i],positive=(contrast(z[:,i])>0).sum(),median=np.median(contrast(z[:,i])))
            kv=keys.index('allKV')
            mix=lambda q,r:np.stack([(q+r)*.5,(q-r)*.5],-1)
            four=bounds(mix(delta[pos],delta[kv]),mix(draws[:,pos],draws[:,kv]),6)
            frac=obs[keys.index('individual')]/(obs[keys.index('individual')]+obs[keys.index('pairAvg')])
            z0=obs[pos]
            assert np.allclose(z0,2*(obs[keys.index('individual')]+obs[keys.index('pairAvg')]))
            t0=reshape(fixed)[:,sel,a]
            y=center(np.take(t0,words,axis=-1))
            sq=norm2(y-y[13:14]).sum((1,2,3))
            rec=1-sq/sq[:1]
            # The donor + axis is common to both objects. For directed rescue use opposite signs on side 1.
            rs={}
            for j,k in [(1,'seasonE'),(3,'seasonF'),(5,'flowerE'),(7,'flowerF'),(9,'random')]:
                target=y[13]
                applied=np.stack([y[j,:,0],y[j+1,:,1]],1)
                rs[k]=1-norm2(applied-target).sum((0,1,2))/sq[0]
            rs['native']=rec[11];rs['reverse']=rec[12]
            out[name]=dict(modes=modes,stateCache=four,individualShare=frac,rescue=rs)
        results[group]=out
    write(d/'effects.json',serialize(results))
    np.savez(d/'energy.npz',**data)
    q=results['within']['latin'];m=q['modes']
    print(tag,'g',np.round(m['L3']['g'],4),'CI',np.round(m['L3']['contrast'],4),'state/cache',np.round(q['stateCache'],4))
    for k in [f'L{i}'for i in range(4)]+list(raw):
        print(k,np.round(m[k]['contrast'][0],4),'full-change',np.round(m[k]['fullMinusClamp'],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:main_effect(tag)

