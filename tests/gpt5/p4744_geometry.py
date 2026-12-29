"""Post-hoc diagnostic: equal energy if centered color readout preserved input angles."""
from p4744_score import *
for k in MODELS:
    d=R/k;s=np.load(d/'state.npz');L=loadmat(d);a=np.load(d/'matrix.npz')
    w=s['N'].astype(float)-s['A'];i=np.arange(len(w));D=w-w[i^2]
    c=cos(D,D[i^1])-cos(D,w[i^5]-w[i^3])
    u=L['free_own']-L['free_omit']
    b=L['eq_free_alias']-L['free_omit'];g=L['eq_free_third']-L['free_omit']
    out=cos(u,b)-cos(u,g)
    wt=2*norm(u)*np.sqrt(a['goal'])/5
    base=mse(u)
    actual=mse(g-u)-mse(b-u)
    diff=wt*(out-c)
    stats={}
    for key in ['all','daily','plant','fresh','clean','known']:
        m=a['mask_'+key]
        def ratio(z):return z[m].mean()/base[m].mean()
        stats[key]=dict(input=c[m].mean(),read=out[m].mean(),isometry=ratio(wt*c),
                        commonLength=ratio(wt*out),real=ratio(actual),extra=ratio(diff),
                        nonpositive=int((c[m]<=0).sum()),swings=int(((c[m]<=0)&(out[m]>0)).sum()))
    stats['extraInterval']=(resample(diff).flatten()/base.mean()).tolist()
    print(k,stats['all'],stats['extraInterval'])
    np.savez(d/'angle.npz',input=c,readout=out,weight=wt)
    write(R/f'{k}_geometry.json',stats)
