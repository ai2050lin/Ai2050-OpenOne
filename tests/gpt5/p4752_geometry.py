"""Common coordinates for the external categories, internal state, routing and native MLP activations."""
from p4752_panel import *
import csv
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def metric(x):
    # 32 categories x 16 labels x 2 frames x 4 properties. Vector pooled over four suffixes.
    u=x[:4096].reshape(32,16,2,4,-1)
    baseline=u[:,:8].mean((0,1),keepdims=True)
    # Each frame's average uses discovery nouns, no held-out labels.
    z=unit(u-baseline)
    proto=unit(z[:,:8,0].mean((1,2)))
    test=unit(z[:,8:,1].mean(2))
    table=test@proto.T
    truth=np.arange(32)[:,None]
    own=np.take_along_axis(table,truth[:,:,None],-1)[...,0]
    gap=own-(table.sum(-1)-own)/31
    a=z[:,8:,0].transpose(0,2,1,3)
    b=z[:,8:,1][:,:,[1,2,3,0]].transpose(0,2,1,3)
    score=(a@b.swapaxes(-1,-2)).mean(1)
    diag=np.diagonal(score,axis1=1,axis2=2)
    # fractional credit under ties
    def rank(y,d):
        return ((y.max(-1)==d)/(y==y.max(-1,keepdims=True)).sum(-1)).mean()
    return [float(rank(table,own)),float(gap.mean()),float(rank(score,diag)),
      float((diag-(score.sum(-1)-diag)/7).mean())],table.mean(1)
def sense(x,sel,front,matched):
    v=x[sel].reshape(32,2,2,2,-1)[:,:,front]
    diff=v[:,:,:, :][:,:,0]-v[:,:,1]
    co=(unit(diff[:,0])*unit(diff[:,1])).sum(-1)
    return [float(co.mean()),float(np.linalg.norm(diff,axis=-1).mean()),float(co[matched].mean())if matched.any()else None]
def analyze(tag):
    d=R/tag;doc=read(R/(tag+'.json'));rows=read(R/'rows.json')
    layer=doc['model']['blocks'];points=read(d/'audit.json')['points']
    sel=np.array([i for i,r in enumerate(rows)if r['task']==4 and r['split']=='hold'])
    lengths=np.array([len(doc['rows'][i]['R'])for i in sel]).reshape(32,2,2,2)
    matched=(lengths[:,:,:,0]==lengths[:,:,:,1]).all((1,2))
    matrices={};coords={}
    def add(key,x,poly=True):
        s,m=metric(x)
        if poly:
            for b in (0,1):s+=sense(x,sel,b,matched)
        coords[key]=s;matrices[key]=m
    for w in points:
        X=np.load(d/f'h{w}.npy',mmap_mode='r')
        for i,name in enumerate(['name','question','last']):
            add(name+str(w),X[i])
    for j in [layer-4,layer-1]:
        z=np.load(d/f'z{j}.npy',mmap_mode='r')
        add('mlp'+str(j),z)
    # word length + character 2/3-grams. Stable signed-free hashing, no lexical labels.
    char=np.zeros((4096,2048),dtype='f');length=np.zeros((4096,24),dtype='f')
    for i,r in enumerate(rows[:4096]):
        length[i,len(doc['rows'][i]['N'])]=1
        w=' '+r['name']+' '
        for size in (2,3):
            for j in range(len(w)-size+1):
                char[i,int(hashlib.sha256(w[j:j+size].encode()).hexdigest()[:8],16)%2048]+=1
    add('letters',char,False);add('length',length,False)
    route=np.load(d/'route.npy',mmap_mode='r')
    names=['nameMass','questionMass','selfMass','nameNorm','questionNorm','headNorm','nameDot','questionDot']
    # Save actual head-level profiles by held-out category/attribute and all three routing roles.
    means=[];select=[];transfer=[]
    for j,r in enumerate(route):
        add('mass'+str(j),r[:,:,:3].reshape(len(rows),-1))
        add('write'+str(j),r[:,:,3:6].reshape(len(rows),-1))
        u=r[:4096].reshape(32,16,2,4,*r.shape[1:])
        means.append(u[:,8:,1].mean(1))
        train=u[:,:8,0,:,:,0].mean((0,1))
        test=u[:,8:,1,:,:,0].mean((0,1))
        select.append(train-train.mean(0));transfer.append(test-test.mean(0))
    np.savez(d/'geometry.npz',**matrices)
    np.savez(d/'profiles.npz',routes=np.array(means),attrFit=select,attrHold=transfer,signals=names)
    lead=[]
    for a in range(4):
        s=np.array(select)[:,a]
        for idx in np.argsort(-abs(s).ravel())[:10]:
            j,h=np.unravel_index(idx,s.shape)
            lead.append([tasks[a],int(j),int(h),float(s[j,h]),float(transfer[j][a,h])])
    write(R/(tag+'_geometry.json'),dict(columns=['classTop1','classCosGap','itemTop1','itemCosGap','postCos','postLength','postEqCos','preCos','preLength','preEqCos'],coords=coords,nEqual=int(matched.sum()),heads=lead))
    print(tag,'equal',int(matched.sum()),'geometry',[(k,np.round(v[:4],3).tolist())for k,v in coords.items()if k in ['letters','name0','name8','last14','last'+str(layer),'mlp'+str(layer-4)]])
if __name__=='__main__':
    for k in sys.argv[1:]or MODELS:analyze(k)
