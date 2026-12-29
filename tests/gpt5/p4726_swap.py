"""Exploratory source-by-recipient contrast with common amplitude and paired bootstrap."""
from p4726_score import *
def swap(t):
    d=R/t
    a=np.load(d/'energy.npz')
    out={}
    for group,ids in groups.items():
        w=weights(len(ids))
        for f,k in enumerate(['latin','alias']):
            z=np.stack([a[name][ids,f]for name in ['allS3','allC3']],1)
            def cross(x):
                v=contrast(x)
                return v[...,0]-v[...,1]
            base=z.sum(0)
            obs=cross(base);drop=cross(base-z);row=cross(z)
            boot=cross((w@z.reshape(len(ids),-1)).reshape(len(w),2,2,2))
            out[group+'_'+k]=dict(value=bounds(obs,boot,12),drop=[drop.min(),drop.max()],positive=(row>0).sum(),equal=bounds(row.mean(),w@row/len(ids),12))
    write(d/'swap.json',serialize(out))
    print(t,[(k,np.round(v['value'],3),v['positive'])for k,v in out.items()if not k.startswith('exclude')])
if __name__=='__main__':
    for t in MODELS:swap(t)
