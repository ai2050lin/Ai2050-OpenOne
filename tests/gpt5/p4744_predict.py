"""P4744, frozen group-excluded prediction of free and Gate-clamped responses."""
from p4744_panel import *
from p4743_predict import dot,norm,cos,metadata,geom,ridge
axes=['own','alias','third','ind','indrev']
def targets(L):
    a=L['free_own']-L['free_omit']
    out=[]
    for name in axes:
        b=L['free_'+name]-L['free_omit'];g=L['g_'+name]-L['free_omit']
        l=dot(g,b)/np.maximum(dot(b,b),1e-10)
        r=g-l[:,None]*b
        out.append(np.stack([l,cos(a,g)-cos(a,b),dot(r,r)/np.maximum(dot(g,g),1e-10),cos(a,b),norm(g)/np.maximum(norm(b),1e-10),dot(r,a)/np.maximum(dot(a,a),1e-10)],1))
    return np.stack(out,1)
def predict44(tag,rows,fs):
    d=old43/tag;rr=read(old43/f'{tag}.json')['rows']
    y=targets(dict(zip(read(d/'arms.json'),center(np.load(d/'scores.npz')['logits'].astype(float)))))
    oldx=np.load(d/'early.npz')
    # Expand a virtual second prompt to use the exact 4743 feature definitions.
    new=[x for r in rows for x in (r,r)]
    oldmeta=metadata(rr);newmeta=metadata(new)[::2]
    masks=[]
    for f in range(4):
        blocked={x['name'].casefold() for i,x in enumerate(rows)if i//8%4==f}
        masks.append(np.array([r['name'].casefold()not in blocked for r in rr]).reshape(-1,16).all(1).repeat(16))
    out={'mask':np.stack(masks)}
    def fit(name,x,q):
        v=np.zeros((len(rows),5,6))
        for f,use in enumerate(masks):
            test=np.arange(len(rows))//8%4==f
            assert use.sum()>=16*60
            v[test]=ridge(x[use],y[use].reshape(use.sum(),-1),q[test]).reshape(-1,5,6)
        out[name]=v
    fit('lex',oldmeta,newmeta)
    for k,v in fs.items():
        x=geom(oldx['h'+str(k)]);q=geom(v.repeat(2,axis=1))[::2]
        fit('hs'+str(k),np.c_[oldmeta,x,x[np.arange(len(x))^8]],np.c_[newmeta,q,q[np.arange(len(q))^4]])
        out['design'+str(k)]=np.c_[q,q[np.arange(len(q))^4]]
    return out
