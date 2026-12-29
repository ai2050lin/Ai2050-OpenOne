"""Exploratory within-name covariance. Restricted to four V coordinates per KV head."""
from p4750_score import *
def position(k):
    doc=read(R/(k+'.json'));rows=doc['test'];n=len(rows)
    a=np.load(R/k/'testMark.npz')
    p=a['a'][:n].astype(float);v=a['v'][:n].astype(float)
    length=np.array([len(w['N'])for w in rows])
    mask=(np.arange(12)[None,:]<length[:,None])[:,None,None,:]
    assert not np.any(p*~mask) and not np.any(v*~mask[...,None])
    def parts(x,y):
        cnt=mask.sum(-1,keepdims=True)
        avg=x.sum(-1,keepdims=True)/cnt
        mean=y.sum(-2,keepdims=True)/cnt[...,None]
        flat=join(avg*mask,mean*mask[...,None])
        within=join((x-avg)*mask,(y-mean)*mask[...,None])
        total=join(x,y)
        assert abs(total-flat-within).max()<1e-7
        return [total,flat,within]
    total,flat,within=parts(p,v)
    # Exact second moment of the covariance term for uniform V permutations inside a name.
    count=mask.sum(-1,keepdims=True)
    pc=(p-p.sum(-1,keepdims=True)/count)*mask
    vc=(v-v.sum(-2,keepdims=True)/count[...,None])*mask[...,None]
    null= (pc**2).sum(-1)[...,None]*np.repeat((vc**2).sum(-2),p.shape[2]//v.shape[2],axis=2)/np.maximum(1,count-1)
    from itertools import permutations
    for i in range(3):
        t=length[i];assert t<=9
        brute=np.mean([np.einsum('hw,hwc->hc',pc[i,0,:,:t],np.repeat(vc[i,0][:,perm,:],p.shape[2]//v.shape[2],axis=0))**2 for perm in permutations(range(t))],axis=0)
        np.testing.assert_allclose(brute,null[i,0],rtol=1e-6,atol=1e-9)
    f=np.load(R/k/'forecast.npz')
    def forecast(name):
        x=f[name+'_a'].astype(float);y=f[name+'_v'].astype(float)
        return parts(x*mask,y*mask[...,None])
    # Oracle ablations defined solely after scoring; preserve the held-out true factor explicitly.
    pa=f['joint_a'].astype(float)*mask
    pv=f['joint_v'].astype(float)*mask[...,None]
    predicted=forecast('joint')
    z={}
    for q,ix in [('all',np.ones(n,bool)),('equal',eligible(rows)[1])]:
        subsets=[]
        for site in [slice(None),0,1]:
            def avg(g,h):return float((g[ix,site]*h[ix,site]).mean())
            den=avg(total,total)
            def cost(x):return avg(x-total,x-total)/den
            dot=(within[ix,site]*total[ix,site]).reshape(ix.sum(),-1).sum(1)
            scale=(total[ix,site]**2).reshape(ix.sum(),-1).sum(1)
            coeff=dot/np.maximum(scale,1e-20)
            uniform=null[ix,site].mean()
            subsets.append(dict(n=int(ix.sum()),median=float(np.median(coeff)),overHalf=int((coeff>.5).sum()),flat=avg(flat,flat)/den,within=avg(within,within)/den,
                nullWithin=uniform/den,nullProjection=uniform/(uniform+avg(flat,flat)),lift=avg(within,within)/uniform,
                cross=2*avg(flat,within)/den,withinProjected=avg(total,within)/den,flatCost=cost(flat),withinCost=cost(within),
                jointCost=cost(predicted[0]),trueA=cost(join(p,pv)),trueV=cost(join(pa,v))))
        z[q]=subsets
    write(R/(k+'_position.json'),z)
    print(k,z['all'][0],z['equal'][0]['withinProjected'])
if __name__=='__main__':
    for k in sys.argv[1:]or MODELS:position(k)
