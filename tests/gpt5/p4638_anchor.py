"""Exploratory same-name transfer using the old natural answer. No B test labels used in fitting."""
from p4638_base import *
def main():
    check_write(L,1<<26)
    doc=read(L/'design.json');r=doc['rows'];old=read(I/'design.json')['rows']
    tr,ts=[read(I/k/'audit.json')['ix']for k in ['fit1','test1']]
    assert tr==read(L/'lock.json')['tr'] and ts==read(L/'lock.json')['ts'][:len(ts)]
    for i in tr+ts:assert (r[i]['id'],r[i]['name'])==(old[i]['id'],old[i]['name'])
    a=np.load(I/'test1/y.npy')[0].astype(float)
    b=np.load(I/'fit1/y.npy')[0].astype(float)
    c=np.load(L/'fit1/y.npy')[0].astype(float)
    y,z=np.load(L/'test1/y.npy')[:,:len(ts)].astype(float)
    w=np.load(L/'weights.npz');base=np.load(L/'base.npz')
    e=np.load(L/'effect.npz')['second'][ts]
    args={k:base[k][ts] for k in ['joint','name']}
    args['A']=a;args['offset']=a+(c-b).mean(0);args['residual']=a+w['x14'][ts]@(c-b)
    x=y.argmax(1);v=z.argmax(1);m=x!=v
    out=dict(n=len(ts),changes=int(m.sum()),models={})
    j=np.arange(len(ts))
    for k,u in args.items():
        p=u.argmax(1);q=(u+e).argmax(1)
        err=(u-y)[j,x]-(u-y)[j,v]
        out['models'][k]=dict(start=int(sum(p==x)),end=int(sum(q==v)),both=int(sum((x==p)&(v==q)&m)),fp=int(sum((p!=q)&~m)),detect=int(sum((p!=q)&m)),median=float(np.median(abs(err[m]))))
    write(L/'anchor.json',out);print(out)
if __name__=='__main__':main()
