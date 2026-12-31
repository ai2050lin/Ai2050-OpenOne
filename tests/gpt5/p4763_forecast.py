"""Fixed offline split. Fit activations and token classifiers using training rows only."""
from p4763_panel import *
def getset(k):
    d=R/k;doc=read(R/f'{k}.json');rows=read(R/'rows.json')
    bad={rows[i]['family'].lower() for i in read(d/'audit.json')['topChanges']}
    ix=np.array([i for i,r in enumerate(rows)if r['family'].lower() not in bad and r['split']=='hold'])
    fit=np.array([i for i,r in enumerate(rows)if r['family'].lower() not in bad and r['split']=='fit'])
    assert not {rows[i]['family'].lower() for i in ix}&{rows[i]['family'].lower() for i in fit}
    return d,doc,rows,fit,ix
def dataz(d,doc,ids):
    return np.concatenate([np.load(d/f'B{j}.npz')['z'][0,ids].astype(float) for j in sorted(doc['target'],key=int)],1)
def forecast(k):
    d,doc,rows,j,u=getset(k)
    y=dataz(d,doc,j)
    tokens=np.load(d/'natural.npz')['ids'][j,:2]
    vocab,cols=np.unique(tokens,return_inverse=True)
    target=np.concatenate([y,*[np.eye(len(vocab))[col]for col in cols.reshape(-1,2).T]],1)
    center=target.mean(0)
    pred={}
    def keep(name,v):
        L=y.shape[1];pred[name]=v[:,:L]
        pred[name+'Token']=np.column_stack([vocab[h.argmax(1)]for h in np.split(v[:,L:],2,axis=1)])
    typ=np.array([r['task'] for r in rows])
    means={a:target[typ[j]==a].mean(0)for a in tasks}
    keep('baseline',np.stack([means[typ[i]]for i in u]))
    keep('global',np.tile(center,(len(u),1)))
    for b in (0,8,14):
        h=np.load(d/f'hs{b}.npz');x=np.column_stack([h['avg'],h['tip']]).astype(float)
        x=x-x[j].mean(0)
        norm=(x[j]**2).sum(1).mean()
        gram=x[j]@x[j].T/norm
        weights=np.linalg.solve(gram+np.eye(len(j)),target-center)
        keep(f'hs{b}',center+(x[u]@x[j].T/norm)@weights)
    path=R/f'{k}_forecast.npz'
    np.savez(path,fit=j,hold=u,**pred)
    write(R/f'{k}_prediction.json',dict(time=time.strftime('%F %T'),sha=sha(path),code=sha(Path(__file__))))
    print(k,len(j),len(u),y.shape,flush=True)
if __name__=='__main__':
    for k in (sys.argv[1:] or MODELS):forecast(k)
