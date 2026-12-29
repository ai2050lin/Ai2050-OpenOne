from p4707_panel import *
from p4705_predict import solve
ARMS=['drop','rescue','wrong','flip','noise','twice','whole']
def sq(x):return (x*x).sum(-1,keepdims=True)
def effects(z):
    # Within each block of four: verb 0 both cues, then verb 1 both cues.
    i=np.flatnonzero((np.arange(len(z['base']))&2)==0)
    def slope(k):return center(z[k+'p'].astype(float)-z[k+'m'])*5
    a,b=slope('A'),slope('B')
    aa,ab,ba,bb=a[i],b[i],b[i^2],a[i^2]
    c=(aa+ab+ba+bb)/4;rec=(aa+ab-ba-bb)/4
    inp=(aa-ab+ba-bb)/4;inter=(aa-ab-ba+bb)/4
    d=center(z['goal'].astype(float)-z['base'])
    d=(d[i]+d[i^2])/2
    def proj(v):return (v*d).sum(1,keepdims=True)/(1+sq(d))
    return np.column_stack([c,rec,proj(c),proj(rec),inp,inter,d])
ranges={'common':slice(0,11),'receiver':slice(11,22),'gain':slice(22,23),'gainDelta':slice(23,24),'input':slice(24,35),'joint':slice(35,46),'d':slice(46,57)}
def early_grams(tag,root,doc):
    y=effects(np.load(prev06/tag[0]/'test.npz'))
    rows=doc['dyn']+doc['binary']
    ii=np.flatnonzero((np.arange(len(rows))&2)==0)
    signs=np.array([1 if rows[i]['chosen']else -1 for i in ii])
    frames0=np.array([rows[i]['frame']for i in ii])
    # Balanced template for each paired response. No test endpoints.
    template=np.vstack([y[frames0[:256]==v].mean(0)for v in frames0])
    signed=np.outer(signs[:256],signs)
    answer=dict(template=template[256:],mean=np.broadcast_to(y.mean(0),(128,57)))
    for k in [0,8,14]:
        grams=np.load(root/f'features{k}.npy').astype(float)
        j=ii[:256]
        def block(g,p,q):return g[np.ix_(j^p,ii^q)]
        def normal(x):return x/max(1e-6,np.trace(x[:,:256])/256)
        ctx=grams[4:11].mean(0)
        av=sum(block(ctx,p,q) for p in (0,2)for q in (0,2))*.25
        delta=normal(block(ctx,0,0)-block(ctx,0,2)-block(ctx,2,0)+block(ctx,2,2))
        name=normal(block(grams[:4].mean(0),0,0))+normal(block(grams[11:].mean(0),0,0))
        def fit(g):
            # 256 training points. Include an unpenalised intercept.
            x=g-g[:,:256].mean(1,keepdims=True)
            x=x-x.mean(0)
            t=y-template[:256]
            return template[256:]+t.mean(0)+x[:,256:].T@np.linalg.solve(x[:,:256]+.05*np.eye(256),t-t.mean(0))
        answer['plain'+str(k)]=fit(av+av*av+delta)
        # Sign-odd targets are oriented by the cue; scalar projections are sign-even.
        def orient(ss):
            g=name*ss+.5*normal(av)+.5*delta+.25*normal(name*ss*av)+.25*normal(name*ss*delta)
            return fit(g)
        pred=orient(signed)
        pred[:,22:24]=orient(1.)[:,22:24]
        answer['h'+str(k)]=pred
    assert all(np.isfinite(x).all()for x in answer.values())
    np.savez(root/'pred.npz',**answer)
    write(root/'forecast.json',{p.name:sha(p)for p in [root/'pred.npz',*root.glob('features*.npy')]})
