"""All paired contrasts: same color pair for target and independently chosen control."""
from p4588_material import *
import itertools
sel=jsonread(D/'selection.json');pairs=sel['pairs']
pe,pc,rare,major=[np.array([z[k]for z in pairs]) for k in ['e','c','rare','major']]
fp=fam[pe]
ge=gen[pe]
ff,inv=np.unique(fp,return_inverse=True)
n=len(pairs)
weights=np.random.default_rng(4588).multinomial(len(ff),np.full(len(ff),1/len(ff)),8000)[:,inv].astype(float)
weights/=weights.sum(1,keepdims=True)
flip=np.array(list(itertools.product([1.,-1.],repeat=len(ff))))[:,inv]
def stat(v):
    a=np.array(v,dtype=float).reshape(n,-1).mean(1)
    return dict(value=float(a.mean()),ci=np.quantile(weights@a,[.025,.975]).tolist(),positive=int((a>0).sum()),family=float(np.mean([a[fp==x].mean() for x in ff])),genus=float(np.mean([a[ge==x].mean() for x in set(ge)])),loo=[float(min(a[fp!=x].mean()for x in ff)),float(max(a[fp!=x].mean()for x in ff))])
def holm(x):
    p={k:float(np.mean((flip@v.reshape(n,-1).mean(1))>=v.reshape(n,-1).mean(1).sum()-1.e-9))for k,v in x.items()}
    prev=0;ret={}
    for j,k in enumerate(sorted(p,key=p.get)):
        prev=max(prev,(len(p)-j)*p[k])
        ret[k]=[p[k],min(1.,prev)]
    return ret
def load77(name):
    z=D77/name;check(z,jsonread(D77/'index.json')['files'][name])
    return np.load(z,mmap_mode='r')
def oldscore():
    return np.stack([load77(f'score_{j}.npy').reshape(N,2,2,2,18,11) for j in range(2)],axis=2).astype('f8')
def hue(y,r,h):
    a=np.moveaxis(y,-1,1)
    return a[np.arange(len(a)),r]-a[np.arange(len(a)),h]
def dec(y):
    a,b=[hue(y[i],rare,major) for i in (pe,pc)]
    return a,b,a-b
def controls():
    check88()
    ref=jsonread(HOME/'final.json')['files']
    for f in [D77/'index.json',D77.parent/'offline_plan.json']:
        check(f,ref[f.relative_to(ROOT).as_posix()])
    s=oldscore()
    y=s[:,:,:,:,1,0];labels=y.argmax(-1)
    bad=np.sum(np.sum(y==y.max(-1,keepdims=True),axis=-1)>1)
    out=dict(count=n,genus=len(set(ge)),family=len(ff),companions=len(set(pc)),ties=int(bad))
    for i in range(2):
        table=list(csv.DictReader((A/'by_item.csv').open(encoding='utf-8-sig')))
        ch='黑蓝棕灰绿橙粉紫红白黄'
        for z in table:
            if int(z['template'])==i:
                j=next(j for j,x in enumerate(plants) if x['id']==z['code'])
                need(ch[labels[j,int(z['form']),i,int(z['focus'])]]==z['F'],'P4577 readout')
    for k,items in [('all',sel['examples']),('matched',pairs)]:
        ind,r,h=[np.array([v[m]for v in items])for m in ['e','rare','major']]
        m=hue(y[ind],r,h);top=labels[ind];ok=(top==r[:,None,None,None])
        out[k]=dict(count=len(items),avg=m.mean(0).tolist(),gold=ok.sum(0).tolist(),major=(top==h[:,None,None,None]).sum(0).tolist(),all8=int(ok.all((1,2,3)).sum()),flower4=int(ok[:,:,:,0].all((1,2)).sum()))
    a,b0,d=dec(y)
    hit=(labels[pe]==rare[:,None,None,None])&(labels[pc]==major[:,None,None,None])
    double=d[:,:,:,0]-d[:,:,:,1]
    out['comparison']=dict(delta=stat(d),alias=stat(d[:,1]),latin=stat(d[:,0]),cells=d.mean(0).tolist(),wins=(d>0).sum(0).tolist(),
      focus=stat(double),focusAbs=stat(abs(double)),joint=hit.sum(0).tolist(),four=int((d[:,:,:,0]>0).all((1,2)).sum()),
      fourJoint=int(hit[:,:,:,0].all((1,2)).sum()),all8rank=int((d>0).all((1,2,3)).sum()),all8joint=int(hit.all((1,2,3)).sum()),agreeFocus=stat((double[:,0]*double[:,1]>0).astype(float)))
    old={}
    for j,k in enumerate(ARMS):
        _,_,z=dec(s[:,:,:,:,0,j])
        if not j:cut=z
        old[k]=dict(raw=stat(z),rescue=stat(z-cut),byForm=[stat(v) for v in (z[:,0]-cut[:,0],z[:,1]-cut[:,1])])
    out['existing']=old
    names=sel['used'];other={'violet','grey','cream','scarlet','lavender','gold','crimson','silver'}
    out['screen']=dict(cues=[plants[i]['id']for i in names if any(w in ' '.join(plants[i]['names']).lower()for w in list(other)+'black blue brown gray green orange pink purple red white yellow'.split())],nameOverlap=sum(bool(set(plants[i]['token'][0])&set(plants[i]['token'][1]))for i in names))
    save(D/'baseline.json',out)
    np.savez(D/'baseline.npz',a=a,b=b0,delta=d,hit=hit,top=labels)
    print(out['all'],out['matched'],out['comparison'],out['screen'])
if __name__=='__main__':controls()
