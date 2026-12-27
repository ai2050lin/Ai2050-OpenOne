"""Layer atlas. Separate prompt reuse (across objects) from within-object changes in the receiver."""
from p4688_metrics import *
def ratio(x):
    # native array [layers,object,role,channels], at fixed template and role, no label input
    avg=x.mean(1,keepdims=True)
    return (avg**2).mean((1,2,3))/np.maximum((x*x).mean((1,2,3)),1e-30)
def rolechange(x):
    return np.sqrt(((x[:,:,1]-x[:,:,0])**2).mean((1,2)))/np.maximum(np.sqrt((x**2).mean((1,2,3))),1e-20)
def compute(tag):
    d=B/tag[0]
    v=np.load(d/'values.npy',mmap_mode='r')
    raw=np.load(d/'direct.npy').astype(float)
    select=np.flatnonzero(np.arange(v.shape[1])%12//2==2)
    a=v[:,select].astype(float).reshape(40,-1,2,v.shape[-1])
    w=raw[:,select].sum(2).reshape(40,-1,2,11)
    err=max(float(np.max(abs(v[k,::2]-v[k,1::2]))) for k in range(40))
    assert err<1e-5
    # Post hoc: frozen early prediction weights applied to the hidden V vectors themselves
    train=np.load(B/(tag[0]+'t')/'values.npy',mmap_mode='r')
    base=np.arange(len(train[0]))%12<4
    obs=dict(layer=np.arange(40),commonV=ratio(a),commonW=ratio(w),roleV=rolechange(a),roleW=rolechange(w),
        rmsW=np.sqrt((w*w).mean((1,2,3))),meanVRMS=np.sqrt((a*a).mean((1,2,3))))
    for slot in range(4):
        r=raw[:,select,slot]
        obs['wSlot'+str(slot)]=np.sqrt((r*r).mean((1,2)))
    weights=dict(np.load(d/'weights.npz'))
    for lvl in LEVELS:
        coeff=weights[str(lvl)][select]
        gain=[]
        for k in range(40):
            t=train[k,base].astype(float)
            target=a[k].reshape(len(select),-1)
            mu=np.stack([t[j::2].mean(0)for j in range(2)])
            estimate=coeff@(t-mu[np.arange(len(t))%2])+mu[np.arange(len(select))%2]
            gain.append(1-(demean(target-estimate)**2).sum()/(demean(target)**2).sum() if k>=lvl else None)
        obs[f'valueFrom{lvl}']=gain
    with (B/f'{tag}_layers.csv').open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.writer(f);writer.writerow(list(obs));writer.writerows(zip(*obs.values(),strict=True))
    y=truth(d)[select]
    effects={}
    for key,x in [('W',y[:,0]),('G',y[:,1]),('Y',y[:,2]),('deltaG',y[:,4]),('Wbands',y[:,11:15]),('Gbands',y[:,7:11])]:
        x=x.reshape(96,2,-1,11).transpose(2,0,1,3)
        effects[key]=dict(common=ratio(x).tolist(),role=rolechange(x).tolist())
    def pooled_cos(u,v):
        return float((u*v).sum()/(np.linalg.norm(u)*np.linalg.norm(v)+1e-20))
    effects['WG']=[pooled_cos(fun(y[:,0]),fun(y[:,1]))for fun in [lambda a:a,demean]]
    effects['roleMaxError']=err
    effects['peakWrite']=int(np.argmax(obs['rmsW']))
    write(B/f'{tag}_atlas.json',effects)
    print(tag,err,effects['peakWrite'],effects['W'],effects['G'],effects['WG'])
if __name__=='__main__':
    for tag in sys.argv[1:]or models:compute(tag)
