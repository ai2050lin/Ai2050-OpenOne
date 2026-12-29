"""P4745: layer-local geometry, frozen P4744 name-excluded forecast."""
from p4745_panel import *
def angles(v):
    i=np.arange(len(v));a=v-v[i^2]
    out=[]
    for r in [3,7]:
        b=v[i^1]-v[i^r];w=v[i^5]-v[i^r]
        out.extend([cos(a,b),cos(a,w),cos(b,w),np.log1p(norm(b)),np.log1p(norm(w))])
    return np.stack(out+[np.log1p(norm(a))],1).astype(float)
def design(rows,fs):
    m=metadata([x for row in rows for x in [row,row]])[::2]
    z={'lex':m}
    for k in [0,8,14]:
        f=fs['h'+str(k)]
        m=np.column_stack([m]+[angles(v) for v in f])
        z['hs'+str(k)]=m
    return z
def forecasts(tag,rows,fs):
    d=old44/tag;rr=read(old44/f'{tag}.json')['rows']
    old=design(rr,np.load(d/'early.npz'));new=design(rows,fs)
    l=dict(zip(read(d/'arms.json'),center(np.load(d/'scores.npz')['logits'].astype(float))))
    a=l['free_own']-l['free_omit']
    w=np.load(d/'state.npz');v=w['N']-w['A'];x=angles(v)
    u=x[:,0]-x[:,1];v2=x[:,5]-x[:,6]
    q=cos(a,l['free_alias']-l['free_omit'])-cos(a,l['free_third']-l['free_omit'])
    y=np.stack([u,v2,q,q-u],1)
    out={key:np.zeros((len(rows),4))for key in new};masks=[]
    for f in range(4):
        test=np.arange(len(rows))//8%4==f
        banned={r['name'].casefold()for r,j in zip(rows,test)if j}
        use=np.array([r['name'].casefold() not in banned for r in rr]).reshape(-1,8).all(1).repeat(8)
        assert use.sum()>=8*140
        masks.append(use)
        for key in new:out[key][test]=ridge(old[key][use],y[use],new[key][test])
    return dict(**out,masks=np.stack(masks))
