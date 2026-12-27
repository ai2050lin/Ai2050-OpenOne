"""Exploratory geometry of role by assignment, aligned across two vocabulary sets and distances."""
from p4685_panel import *
import csv
def length(v):return np.sqrt(np.einsum('...i,...i->...',v,v))
def cos(x,y):
    n=length(x)*length(y)
    return np.divide((x*y).sum(-1),n,out=np.full_like(n,np.nan),where=n>1e-12)
def geometry(tag):
    root=B/tag[0]
    assert sha(root/'last.npy')==read(root/'done.json')['last.npy']
    state=np.load(root/'last.npy',mmap_mode='r')
    rows=[]
    profiles={}
    for k,x in enumerate(state):
        # 32 pairs, 2 record vocabularies, 3 queries, 2 gaps, 2 assignments, 2 roles.
        a=x[:1536].astype(float).reshape(32,2,3,2,2,2,-1)
        r=(a[...,0,:]-a[...,1,:])*.5
        d=(r[...,0,:]-r[...,1,:])*.5
        main=(r[...,0,:]+r[...,1,:])*.5
        if k==0:assert np.all(d==0)
        for kind,slice_ in [('diff',slice(0,24)),('same',slice(24,32))]:
            v=d[slice_]
            for q in range(3):
                y=v[:,:,q]
                z=v[:,:,0]
                fields=dict(size=length(y),role=length(main[slice_][:,:,q]),
                    cosRepeat=cos(y,z),otherPair=cos(y,np.roll(z,2,axis=0)),
                    otherVocab=cos(y,z[:,::-1]),cosGap=cos(y,y[:,:,::-1]))
                for gap in range(2):
                    row=[k,kind,q,gap*16]
                    for f,m in fields.items():
                        t=m[:,:,gap]
                        row.append(float(np.nanmean(t)) if np.isfinite(t).any() else None)
                        profiles.setdefault(f'{kind}_{q}_{gap}_{f}',[]).append(t)
                    rows.append(row)
        if k%10==0:print(tag,k,flush=True)
    with (B/f'{tag}_geometry.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['hs','group','query','gap',*fields])
        w.writerows(rows)
    np.savez(B/f'{tag}_profiles.npz',**profiles)
if __name__=='__main__':
    for tag in sys.argv[1:]:geometry(tag)
