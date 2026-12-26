"""Full token-row embedding gradients. Source rows and dense B0 matrices have different overlap rules."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
from p4652_panel import *
from p4651_audit import f,dot,norm,cosine
import csv
I=np.arange(64)
pair=I^1
def ci(v,mask=None,group=None):
    if group is None:group=I//2
    if mask is None:mask=np.ones(len(v),bool)
    group=group[mask];v=np.asarray(v,dtype=float)[mask]
    assert np.isfinite(v).all()
    if not len(v):return None
    _,j=np.unique(group,return_inverse=True)
    x=np.bincount(j,v)/np.bincount(j)
    boot=np.random.default_rng(4652).choice(x,(5000,len(x))).mean(1)
    return np.round([x.mean(),*np.quantile(boot,[.025,.975])],6).tolist()
def sheet(name,rows):
    with (B/name).open('w',encoding='utf-8-sig',newline='')as out:
        h=csv.DictWriter(out,fieldnames=list(rows[0]));h.writeheader();h.writerows(rows)
def masks(a):
    def name(r):return set(r['ids'][r['start']:r['end']])
    def clean(o):return [bool(name(o['rows'][0])&set(r['ids'])) for r in o['rows']]
    hits=np.array(list(map(clean,a)))
    alias=~hits[:,[2,5]].any(1)
    tail=np.array([o['external'][0]['match']==[False,True] and o['matched']for o in a])&~hits[:,7]
    head=np.array([o['external'][2]['match']==[True,False] for o in a])&~hits[:,7]
    return hits,alias,tail,head
def kernel(u,d,v,e):
    return ((u@v.swapaxes(-2,-1))*(d@e.swapaxes(-2,-1))).sum((1,2),dtype=float)
def similarity(u,d,v,e):
    return kernel(u,d,v,e)/np.sqrt(kernel(u,d,u,d)*kernel(v,e,v,e))
def branch(z):
    h=z.sum(1)
    return np.stack([dot(x,h)/dot(h,h)for x in z.transpose(1,0,2,3)],1)
def atlas(tag):
    t=tag[0]+'1';p=B/t
    check_write(B,50<<20)
    a=read(B/(tag+'.json'));g=np.load(L/t/'plantgrad.npz');w=np.load(L/t/'plantsteps.npz')
    j=np.load(p/'atlas.npz')
    assert j['roles'].tolist()==[2,6,7,8,9]
    assert (w['targets']==w['targets'][pair]).all()
    assert (j['err']<[1e-4,.002]).all()
    for i,o in enumerate(a):
        for r,m in [(0,4),(2,5)]:assert o['rows'][r]['ids']==a[i^1]['rows'][m]['ids']
        r,s=o['rows'][0],o['rows'][9];assert r['ids'][:r['end']]==s['ids'][:s['end']]
    hits,alias,tail,head=masks(a)
    z=g['z'];Z=j['z'];token=j['ids'];ids=g['ids'];h=z[:,0].sum(1)
    x=w['uj'];u=x[:,:x.shape[1]//2];del x
    x=w['dj'];d=x[:,:x.shape[1]//2];del x
    v,e=j['u'],j['d']
    # Training d is a positive rescaling of the true derivative and used only in cosines.
    def loc(k):
        m=np.arange(u.shape[1])
        return np.array([(m>=o['rows'][k]['start'])&(m<o['rows'][k]['end'])for o in a])[:,:,None]
    assert np.max(abs(u*loc(0)-v[4::5]*loc(9)))<.002
    audit={};arrays={};out=[]
    for r in range(10):
        if r in (0,1,3):
            y,b=z[:,r],ids
        elif r==4:y,b=z[pair,0],ids[pair]
        else:
            ix=np.arange(64)*5+[2,6,7,8,9].index(2 if r==5 else r)
            if r==5:ix=ix[pair]
            y,b=Z[ix],token[ix]
        for i,o in enumerate(a):
            row=o['rows'][r]
            assert set(b[i][b[i]>=0])==set(row['ids'][row['start']:row['end']])
        n=y.sum(1)
        inter=(ids[:,:,None]==b[:,None,:])&(ids[:,:,None]>=0)
        direct=dot(h,inter.astype('f')@n)/(norm(h)*norm(n))
        values=dict(E=direct,pooled=cosine(h.sum(1),n.sum(1)),length=norm(n),overlap=inter.sum((1,2)),promptHit=hits[:,r])
        proj=branch(y)
        assert np.max(abs(proj.sum(-1)-1))<1e-4
        for k,name in enumerate(['res','Q','K','V']):values[name]=proj[:,k]
        if r in [0,1,3]:
            gram=g['wgram'];values['W']=gram[:,0,r]/np.sqrt(gram[:,0,0]*gram[:,r,r])
        else:
            if r==4:uu,dd=u[pair],d[pair]
            else:uu,dd=v[ix],e[ix]
            values['W']=similarity(u,d,uu,dd)
            values['Wname']=similarity(u,d*loc(0),uu,dd*loc(r))
        audit[str(r)]={key:ci(val)for key,val in values.items()}
        arrays[r]=values
        for i,o in enumerate(a):
            out.append(dict(item=o['item'],name=o['name'],role=r,context=o['rows'][r]['text'].replace('\n',' | '),**{k:val[i] for k,val in values.items()},**({}if 'Wname'in values else {'Wname':''})))
    sheet(tag+'_grad.csv',out)
    # Four contexts sharing exact input rows, including fixed-prefix change.
    context=np.stack([z[:,0],z[:,1],z[:,3],Z[4::5]],1).sum(2).reshape(64,4,-1)
    context/=np.linalg.norm(context,axis=-1,keepdims=True)
    K=context@context.transpose(0,2,1)
    np.savez(B/(tag+'_gram.npz'),cos=K,roles=[0,1,3,9])
    audit['effective_dim4']=ci(16/(K*K).sum((1,2)))
    for key,l,r,mask in [('alias',2,5,alias),('tail',6,7,tail),('head',8,7,head)]:
        audit[key]={k:ci(arrays[l][k]-arrays[r][k],mask)for k in ['E','pooled','W','Wname']}
        audit[key]['directions']=int(mask.sum())
    pr=np.load(L/t/'partgrad.npz');groups=np.array([o['cluster']for o in read(L/(tag+'.json'))[64:]])
    gz=pr['z'].sum(2);kw=pr['wgram']
    audit['part']={str(k):dict(E=ci(cosine(gz[:,0],gz[:,k]),group=groups),W=ci(kw[:,0,k]/np.sqrt(kw[:,0,0]*kw[:,k,k]),group=groups))for k in [1,2,3]}
    audit['errors']=j['err'].tolist()
    write(B/(tag+'_grad.json'),audit)
    print(tag,'atlas',audit['alias'],audit['tail'],audit['effective_dim4'],flush=True)
if __name__=='__main__':atlas(sys.argv[1])
