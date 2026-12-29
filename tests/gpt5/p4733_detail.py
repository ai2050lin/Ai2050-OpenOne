"""Exploratory paired quantities. No new selection or retraining."""
from p4733_score import *
def detail(tag):
    d=R/tag
    a=read(d/'arms.json');s=np.load(d/'scores.npz')
    u=np.load(d/'routes.npz')
    z=u['prod'][0].astype(float)
    gu=u['gu'].astype(float)
    def silu(a):return a/(1+np.exp(-a))
    g=silu(gu[:,:,:3]);v=gu[:,:,3:];dg=g-g[0];dv=v-v[0]
    change=np.stack([dg*v[0],dv*g[0],dg*dv])
    assert np.max(abs(change.sum(0)-(u['prod'][:,:,:3]-z[:,:3])))<.01
    q=center(s['logits'].astype(float)-s['logits'][0].astype(float))
    w=u['down'].astype(float)
    idx=np.arange(1060)
    head=u['stats'][14:,1];sel=u['chosen'][14:]
    mags=head[np.arange(len(head))[:,None],sel]
    out=dict(head_magnitude_ratio=np.percentile(mags[:,0]/mags[:,1],[0,50,100]).tolist(),domain={})
    for key,b in [('plant',idx<800),('food',(idx>=800)&(idx<1056))]:
        def dot(x,y):return float((x[b]*y[b]).sum())
        def decomposition(x):
            c=(x+x[idx^1])/2;d=x-c
            return dot(d,d)/dot(x,x)
        rec=dict(D_share=decomposition(z@w.T),routes={},clamps={})
        for j,k in enumerate(u['edges'][1:],1):
            part=change[:,j];total=part.sum(0)
            rec['routes'][str(k)]=dict(net_share=[dot(x,total)/dot(total,total) for x in part],rms=np.sqrt((part[:,b]**2).mean(1)).tolist())
        # Signed projection and orthogonal response against the total three-cell change.
        for k in ['mlp_locked','att_locked']+[k for k in a if k[0].isdigit()]:
            x=q[7];y=q[a.index(k)];r=dot(y,x)/dot(x,x)
            rec['clamps'][k]=dict(projection=r,orth_ratio=(dot(y-r*x,y-r*x)/dot(x,x))**.5,change_pct=100*(dot(y,y)/dot(x,x)-1))
        out['domain'][key]=rec
    write(R/f'{tag}_detail.json',out)
    print(tag,np.round(out['head_magnitude_ratio'],2))
    for k,r in out['domain'].items():
        print(k,'D share',round(r['D_share'],6),'gate/up/x',np.round(r['routes']['NR']['net_share'],3),'clamps %', {x:round(r['clamps'][x]['change_pct'],2) for x in ('mlp_locked','att_locked')})
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:detail(tag)
