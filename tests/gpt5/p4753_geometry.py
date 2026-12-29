"""Aligned categories from disjoint noun sets. Edges are paired by category, never by head number."""
from p4753_score import *
from itertools import combinations
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)
def related(x):
    u=x[:C].astype(float).reshape(32,4,4,-1)
    z=unit(u-u.mean((0,1),keepdims=True)).mean(2)
    result=0.
    for take in combinations(range(4),2):
        other=[i for i in range(4)if i not in take]
        result+=unit(z[:,take].mean(1))@unit(z[:,other].mean(1)).T/6
    return result
def geometry(tag):
    d=R/tag;doc=read(R/(tag+'.json'));rows=read(R/'rows.json');gr=doc['groups']
    pts=read(d/'audit.json')['points'];res={};names={}
    for j,key in zip(pts,['0','8','14','route','deep','end']):
        x=np.load(d/f'h{j}.npy',mmap_mode='r')
        for pos,v in zip(['name','cue','last'],x):
            if pos=='last'and j==0:continue
            res[pos+key]=related(v)
            m=v[C:C+384].reshape(48,2,2,2,-1).astype(float)
            delta=m[:,:,:,0]-m[:,:,:,1]
            names[pos+key]=dict(crossCue=(unit(delta[:,0])*unit(delta[:,1])).sum(-1).mean(0).tolist(),
                    magnitude=np.linalg.norm(delta,axis=-1).mean((0,1)).tolist())
    a=np.load(d/'route.npy');heads=gr['heads']
    for ix,sl in [('mass',slice(0,3)),('norm',slice(3,6))]:
        res[ix]=related(a[:,:,sl])
    words=[r['name']for r in rows[:C]]
    spelling=np.zeros((C,2048));length=np.zeros((C,24))
    for i,w in enumerate(words):
        length[i,len(doc['rows'][i]['N'])]=1
        for b in (2,3):
            v=' '+w+' '
            for l in range(len(v)-b+1):
                spelling[i,int(hashlib.sha256(v[l:l+b].encode()).hexdigest()[:8],16)%2048]+=1
    res['letters']=related(spelling);res['length']=related(length)
    z=np.load(d/'routed.npy',mmap_mode='r')
    for i in range(5):res['product'+str(i)]=related(z[i])
    np.savez(R/(tag+'_edges.npz'),**res)
    core=a[:C].reshape(32,4,4,*a.shape[1:]).mean((0,1))
    oldp=np.load(old/tag/'profiles.npz')['attrFit'][gr['block']]
    test=core[:,:,0]-core[:,:,0].mean(0)
    out=dict(profile=float(np.corrcoef(oldp.ravel(),test.ravel())[0,1]),groups={},cueOrder=names,
             heads=[dict(head=h,train=oldp[:,h].tolist(),test=test[:,h].tolist())for h in heads])
    for i,task in enumerate(tasks):
        idx=np.arange(i,C,4) if i<4 else np.arange(C,C+384)
        n=32 if i<4 else 48
        sel=a[idx][:,heads].mean((0,1))
        out['groups'][task]=row=dict(mass=sel[:2].tolist(),contribution=sel[3:5].tolist())
        for name,ids in [('S',gr['S'][i]),('U',gr['U'][i]),('active',gr['active'][i])]:
            # RMS perturbation of selected native products scaled by each group's own RMS
            u=z[:,idx][:,:,ids].astype(float)
            dz=np.sqrt(((u[1:]-u[0])**2).mean(-1))
            scale=np.sqrt((u[0]**2).mean())
            row[name]=dict(rms=scale,change=(dz.mean(1)/scale).tolist(),
                    ctrl=ci(((dz[2]-dz[3])/scale).reshape(n,-1).mean(1)),
                    interaction=float(np.linalg.norm(u[3]-u[1]-u[2]+u[0])/max(np.linalg.norm(u[3]-u[0]),1.e-10)))
    write(R/(tag+'_paths.json'),out)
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
