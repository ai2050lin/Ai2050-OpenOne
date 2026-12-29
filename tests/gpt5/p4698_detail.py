"""Supplementary diagnostics only. No refitting or window selection."""
from p4698_score import *
def sections(x):
    template=x.mean(0,keepdims=True)
    pair=x.mean(1,keepdims=True)-template.mean(1,keepdims=True)
    return dict(level=np.broadcast_to(template.mean(1,keepdims=True),x.shape),
                frame=np.broadcast_to(template-template.mean(1,keepdims=True),x.shape),
                pair=np.broadcast_to(pair,x.shape),modulation=x-template-pair)
def analyze(tag):
    out=R/tag[0]
    a=np.load(out/'arms.npz');b=np.load(out/'blind.npz')
    def panel(x):
        return center(x).reshape(len(groups),24,4,11)[:n,:16].transpose(0,2,1,3).reshape(n*4,16,11)
    def table(x,p):
        real,guess=sections(x),sections(p)
        e=sq(x).sum()
        assert abs(sum(sq(k).sum() for k in real.values())-e)<1e-6
        return {k:dict(share=sq(v).sum()/e,recovery=1-sq(v-guess[k]).sum()/sq(v).sum(),
                       cosine=float((v*guess[k]).sum()/np.sqrt(sq(v).sum()*sq(guess[k]).sum()+1e-25)))
                for k,v in real.items()}
    x=panel(a['base']);h=panel(b['jointBase']);z=panel(a['dynamic']);p=panel(b['joint'])
    j=np.arange(len(x))^1
    r=z-x[j];g=p-h[j]
    correction=table(r,g)
    # Same receiver with alternate donor: does the required adjustment change predictably?
    k=np.arange(len(x))^2
    ra=panel(a['alt'])-x[k];ga=panel(b['alt'])-h[k]
    difference=table(r-ra,g-ga)
    contrast=table(z,p)
    raw=sq(panel(a['end12'])-z)-sq(panel(a['end6'])-z)
    sign=(raw>0).sum(1)
    toggles=dict(always6=int((sign==16).sum()),always12=int((sign==0).sum()),mixed=int(((sign>0)&(sign<16)).sum()))
    def equal(x,y):
        return dict(mean=float(x.mean()),greater=int((x>0).sum()),opposite=int((x*y<0).sum()))
    den=sq(z-x)
    obj=raw/np.maximum(den,1e-20)
    ro=raw.reshape(len(raw),2,2,2,2)
    stats={}
    for i,key in enumerate(['prefix','order','format','distance']):
        q=np.moveaxis(ro,i+1,-1).reshape(len(ro),-1,2).mean(1)
        stats[key]=dict(higher6=int((q[:,1]>q[:,0]).sum()),negative_to_positive=int(((q[:,0]<0)&(q[:,1]>0)).sum()),
                        positive_to_negative=int(((q[:,0]>0)&(q[:,1]<0)).sum()))
    # Out-of-context residuals: remove the template average computed only at scoring.
    scored={}
    for key,true,est in [('correction',r,g),('natural',x,h),('full',z,p)]:
        scored[key]=table(true,est)
    # Descriptive robustness to shared nouns: leave one theme out, preserve identical objects.
    robust=[]
    for c in range(10):
        ix=np.arange(n*4)//16!=c
        v=(raw[ix].sum(0)/den[ix].sum(0)).reshape(2,2,2,2)
        robust.append([float(np.diff(np.moveaxis(v,i,-1).reshape(-1,2).mean(0))[0])for i in range(4)])
    write(R/f'{tag}_detail.json',dict(split=scored,donorChange=difference,toggles=toggles,directions=stats,withoutTheme=robust))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:analyze(tag)
