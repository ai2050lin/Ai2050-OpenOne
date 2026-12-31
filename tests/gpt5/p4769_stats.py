"""P4769 evaluations. All primary intervals resample held items, preserving paired prompts."""
from p4769_panel import *
from functools import lru_cache
import csv,re
N=416; M=R/'main';G=R/'decode'
rows=read(R/'rows.json');rr=rows[N:];doc=read(R/'llama.json')
i0=np.arange(len(rr));obj=np.array([r['obj']for r in rr])
mode,frame,order,far,active=[np.array([r[k]for r in rr])for k in ['mode','frame','order','far','active']]
b=(mode=='pair');groups=read(M/'lock.json')['groups']
@lru_cache(100)
def boot(n):return np.random.default_rng(4769).multinomial(n,[1/n]*n,4000)/n
def ci(x,i):
    _,ids=np.unique(obj[i],return_inverse=True)
    v=np.bincount(ids,weights=x[i])/np.bincount(ids)
    return [float(v.mean()),*np.percentile(boot(len(v))@v,[2.5,97.5]).tolist()]
def setup():
    global raw,f,ix,arms,top,values,mass,nat,cat,num
    raw=dict(np.load(M/'scores.npz'))
    f={k:q.reshape(len(rr),4,*q.shape[1:])for k,q in raw.items()if k not in ['z','units']}
    arms=read(M/'audit.json')['arms'];ix=arms.index
    top=f['top'][:,:,:,0];mass=np.load(M/'source.npz')['mass'].reshape(len(rr),4,5)
    values=np.stack([f['lp'][:,k,:,k]for k in range(3)]+[f['category'][:,3]],1)
    nat=np.load(M/'natural.npz')['top'][:,0].reshape(len(rr),4)
    targets=np.array([r['target']for r in rr])
    cat=(nat[:,:,None]==targets[:,None,:]).any(2)
    num=(nat[:,:3]==[220,16,13]).all(1)
def effect(i):
    assert (active[i]==0).all()
    def diff(x):
        a=np.zeros(len(rr));a[i]=x[i+1].astype(float)-x[i];return a
    m=f['m'][:,0]
    deltas={a:diff(m[:,j])for j,a in enumerate(arms)}
    e=deltas['clean'];harm=e-deltas['list']
    err=np.abs(m-m[:,0:1])
    out=dict(n=len(i),both=int((num[i+1]&cat[i,0]).sum()),
        numbered=[int(num[i+k].sum())for k in [0,1]],direct=[int(cat[i+k,0].sum())for k in [0,1]],
        correctAfterNumber=[int((num[i+k]&cat[i+k,3]).sum())for k in [0,1]],
        margin={k:ci(v,i)for k,v in deltas.items()},numberDiff=ci(diff(num),i),
        listRole=ci(harm,i),vsPeer=ci(deltas['peer']-deltas['list'],i),
        recovered=ci(deltas['same']-deltas['opposite'],i),
        mass=ci(diff(mass[:,0,2]),i),byRole=[])
    for k in range(2):
        v=i+k
        out['byRole'].append(dict(listLoss=ci(m[:,0]-m[:,ix('list')],v),mass=ci(mass[:,0,2],v),
          via=ci(err[:,ix('list')]-err[:,ix('via')],v),viaCtrl=ci(err[:,ix('viaCtrl')]-err[:,ix('via')],v),
          flips={a:int((top[v,0,j]!=nat[v,0]).sum())for j,a in enumerate(arms)}))
    return out
def stages(i):
    out=[]
    for k in range(4):
        x=values[:,k];loss=x[:,0:1]-x
        target=loss[:,ix('off'+str(k))]
        peers=np.mean([loss[:,ix('off'+str(j))]for j in range(4)if j!=k],0)
        out.append(dict(n=len(i),clean=ci(x[:,0],i),drop={a:ci(loss[:,j],i)for j,a in enumerate(arms)},
              vsCtrl=ci(target-loss[:,ix('ctrl'+str(k))],i),vsOther=ci(target-peers,i),
              restore=ci(x[:,ix('stageBack')]-x[:,ix('union')],i),
              changes={a:int((top[i,k,j]!=nat[i,k]).sum())for j,a in enumerate(arms)}))
    return out
def main():
    setup();out={}
    assert not read(M/'audit.json')['bad']
    for k,name in enumerate(['instruction','follow']):
        i=i0[b&(frame==k)&(active==0)]
        a=out[name]=effect(i)
        a['cross']={str(t)+str(h):effect(i[(order[i]==t)&(far[i]==h)])for t in range(2)for h in range(2)}
        a['orders']=[effect(i[order[i]==t])for t in range(2)]
        a['stages']=stages(i+1)
        print(name,a['numbered'],a['direct'],a['both'],a['correctAfterNumber'])
        for key in ['numberDiff','listRole','vsPeer','recovered','mass']:print(key,np.round(a[key],5))
        print('D',np.round(a['margin']['clean'],4),'order',*[np.round(s['listRole'],4)for s in a['orders']])
        for v in a['stages']:print([round(v['drop']['off'+str(j)][0],4)for j in range(4)],*[np.round(v[u],4).tolist()for u in ['vsCtrl','vsOther','restore']])
    for v in ['Instruction','Quote']:
        i=i0[(mode==v)&(active==0)];a=out['single'+v]=effect(i)
        print(v,a['numbered'],a['direct'],np.round(a['margin']['clean'],4))
    write(R/'stats.json',out)
if __name__=='__main__':main()
