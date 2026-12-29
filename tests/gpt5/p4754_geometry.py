"""Aligned categories from disjoint noun sets. Edges are paired by category, never by head number."""
from p4754_score import *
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
def geometry(k):
    d=R/k;rows=read(R/'rows.json');doc=read(R/(k+'.json'));g=doc['groups']
    res={};letters=np.zeros((512,2048));length=np.zeros((512,24))
    for i,r in enumerate(rows[:512]):
        length[i,len(doc['rows'][i]['N'])]=1
        w=' '+r['name']+' '
        for b in [2,3]:
            for j in range(len(w)-b+1):letters[i,int(hashlib.sha256(w[j:j+b].encode()).hexdigest()[:8],16)%2048]+=1
    res['letters']=related(letters);res['length']=related(length)
    # Paired, held-token semantic axes. Preserve mouth of the pipeline, without additive template effects.
    signals={}
    def readout(key,x):
        res[key]=related(x)
        y=x[C:N].astype(float).reshape(32,2,2,2,2,-1)
        switched=y[:,:,:,:,0]-y[:,:,:,:,1]
        def diff(v):
            mean=v.mean((0,1),keepdims=True)
            return v-mean
        # Family-specific role response after removing orientation/frame average.
        r=diff(switched)
        item=y[:,0]-y[:,1]
        def sim(x,y):return (unit(x)*unit(y)).sum(-1)
        signals[key]=dict(roleAcrossOrder=ci(grouped(sim(r[:,:,:,0],r[:,:,:,1]))),
            roleAcrossDistance=ci(grouped(sim(r[:,:,0],r[:,:,1]))),
            roleAcrossObject=ci(grouped(sim(r[:,0],r[:,1]))),
            identityAcrossRole=ci(grouped(sim(item[:,:,:,0],item[:,:,:,1]))),
            roleNorm=float(np.linalg.norm(switched,axis=-1).mean()),
            identityNorm=float(np.linalg.norm(item,axis=-1).mean()))
    for j,n in zip(read(d/'audit.json')['points'],['0','8','14','route','deep','end']):
        x=np.load(d/f'h{j}.npy',mmap_mode='r')
        readout('name'+n,x[0])
        if j:readout('last'+n,x[2])
    a=np.load(d/'route.npy')
    res['mass']=related(a[:,:,:3]);res['norm']=related(a[:,:,3:6])
    z=np.load(d/'routed.npy',mmap_mode='r')
    for j in range(len(z)):readout('product'+str(j),z[j])
    # Reuse vs. class selectivity when all frozen heads lose the two sources.
    cl=np.stack([r.mean(0) for r in np.split(a[:512],32)])
    m=a[C:].reshape(32,2,2,2,2,a.shape[1],-1).astype(float)
    first=(np.indices(m.shape[:5])[3]==np.indices(m.shape[:5])[4])[...,None]
    role=m[...,1]-m[...,8]
    position=role*np.where(first,-1.,1.)
    def flat(x):return x.mean((0,1,2,3,4))
    heads=[dict(h=h,selected=h in g['heads'],name=float(flat(m[...,0])[h]),use=float(flat(m[...,1])[h]),ignore=float(flat(m[...,8])[h]),
                role=float(flat(role)[h]),late=float(flat(position)[h])) for h in range(m.shape[5])]
    def arm(x):return ci(grouped(x[...,g['heads']]))
    write(R/(k+'_layers.json'),dict(stages=signals,heads=heads,
        pooled=dict(term=arm(m[...,0]),use=arm(m[...,1]),ignore=arm(m[...,8]),role=arm(role),late=arm(position))))
    np.savez(R/(k+'_edges.npz'),**res)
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
    for k in ['name0','name8','last14','mass','norm','product0','product4','lastend']:
        r=table[k];print(k,np.round(r['adjust'],3),np.round(r['gap'],3))

if __name__=='__main__':
    data={k:geometry(k) for k in (sys.argv[1:] or MODELS)}
    if len(data)==3:compare(data)
