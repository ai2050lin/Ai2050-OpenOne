"""Aligned categories from disjoint noun sets. Edges are paired by category, never by head number."""
from p4755_score import *
from itertools import combinations
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)
def related(x):
    u=x[:512].astype(float).reshape(32,4,4,-1)
    z=unit(u-u.mean((0,1),keepdims=True)).mean(2)
    result=0.
    for take in combinations(range(4),2):
        other=[i for i in range(4)if i not in take]
        result+=unit(z[:,take].mean(1))@unit(z[:,other].mean(1)).T/6
    return result
def roles(x):
    h=x[:E].reshape(32,2,2,2,2,2,-1).astype(float)
    v=h[...,0,:]-h[...,1,:]
    r=v-v.mean((0,1),keepdims=True)
    def sim(p,q):
        a=(unit(p)*unit(q)).sum(-1)
        return ci(a) if np.linalg.norm(p)>1.e-8 and np.linalg.norm(q)>1.e-8 else None
    return dict(raw=sim(v[...,0,:],v[...,1,:]),order=sim(r[...,0,:],r[...,1,:]),object=sim(r[:,0],r[:,1]),
        inner=sim(r[:,:,0],r[:,:,1]),tail=sim(r[:,:,:,0],r[:,:,:,1]),norm=ci(np.linalg.norm(r,axis=-1)))
def geometry(k):
    d=R/k;doc=read(R/(k+'.json'));g=doc['groups']
    obs={};res={};letters=np.zeros((512,2048));length=np.zeros((512,24))
    for i,r in enumerate(read(R/'rows.json')[E:N]):
        length[i,len(doc['rows'][i+E]['N'])]=1
        w=' '+r['name']+' '
        for b in (2,3):
            for j in range(len(w)-b+1):
                letters[i,int(hashlib.sha256(w[j:j+b].encode()).hexdigest()[:8],16)%2048]+=1
    res['letters']=related(letters);res['length']=related(length)
    for j,n in zip(read(d/'audit.json')['points'],['0','8','14','18','20','route','deep','end'],strict=True):
        h=np.load(d/f'h{j}.npy',mmap_mode='r')
        for slot,ii in [('name',0),('last',3)]:
            key=slot+n
            obs[key]=roles(h[ii])
            if n!='0' or slot=='name':res[key]=related(h[ii,E:])
    z=np.load(d/'routed.npy',mmap_mode='r')
    for j,y in enumerate(z):
        obs['product'+str(j)]=roles(y);res['product'+str(j)]=related(y[E:])
    a=np.load(d/'route.npy')
    res['mass']=related(a[E:,:,:3]);res['norm']=related(a[E:,:,3:6])
    att=a[:E].reshape(32,2,2,2,2,2,-1,10).astype(float)
    pref=att[...,1]-att[...,8]
    pos=pref*np.where(np.indices(pref.shape[:-1])[4]!=np.indices(pref.shape[:-1])[5],1.,-1.)[...,None]
    terms=att[...,0]
    def bundle(hh):
        return dict(name=ci(terms[...,hh]),use=ci(att[...,hh,1]),ignore=ci(att[...,hh,8]),role=ci(pref[...,hh]),late=ci(pos[...,hh]))
    heads=dict(A=bundle(g['heads']),B=bundle(g['other']),ctrl=bundle(g['alt']))
    write(R/(k+'_layers.json'),dict(states=obs,heads=heads,perHead=np.stack([x.reshape(-1,x.shape[-1]).mean(0)for x in (terms,pref,pos)]).tolist()))
    np.savez(R/(k+'_edges.npz'),**res)
    print(k,[(h,round(obs[h]['order'][0],3))for h in ['last8','last14','last20','lastroute','lastdeep','product0','product3']])
    return res
def compare(allm):
    i,j=np.triu_indices(32,1)
    nuisance=np.eye(32)[i]+np.eye(32)[j]
    A=np.stack([nuisance[:,q]for q in range(32)]+[allm[k][col][i,j] for k in allm for col in ['length','letters']],1)
    table={}
    for key in next(iter(allm.values())):
        y=np.stack([v[key][i,j]for v in allm.values()],1)
        def corr(v):
            return np.corrcoef(v.T)[np.triu_indices(3,1)].tolist() if v.std(0).min()>1.e-10 else None
        table[key]=dict(raw=corr(y),adjust=corr(y-A@np.linalg.lstsq(A,y,rcond=1.e-9)[0]),
            gap=[float(np.diag(v[key]).mean()-v[key][i,j].mean()) for v in allm.values()])
    write(R/'relations.json',table)
    for k in ['name0','name8','last14','mass','norm','product0','product3','lastend']:
        r=table[k];print(k,np.round(r['adjust'],3),np.round(r['gap'],3))


if __name__=='__main__':
    data={k:geometry(k)for k in sys.argv[1:]or MODELS}
    if len(data)==3:compare(data)
