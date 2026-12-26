"""Score prospectively frozen predictions and decompose local VJPs. Inputs are raw stage files."""
from p4655_predict import *
from p4654_paths import recovery
from p4654_audit import blue,f
q=read(O53/'qualification.json')
ds=q['dirs'];group=np.array([d['block']for d in ds]);N=len(ds)
gold=np.array([d['gold']for d in ds]);strict=np.array([d['strict']for d in ds])
ids=np.array([d['a']for d in ds])
example=20
assert q['items'][ids[example]]['names'][0]=='rice'
bands=[(0,8),(8,14),(14,26),(26,32),(32,40),(0,40)]
def boot(v):return bootstrap(np.asarray(v).reshape(N,-1).mean(1),group)
def cos(a,b):
    return (normalized(a)*normalized(b)).sum(-1)
def center(x):return x-x.mean(0,keepdims=True)
def delta(x):return x[:,1::2]-x[:,::2]
def score(tg,D,Y):
    path=B/(tg+'_pred.npz')
    assert read(B/'prediction.json')[str(path.relative_to(ROOT))]==sha(path)
    z=np.load(path);assert np.array_equal(z['tt'],ids)
    true=labels(Y,D);d=true[...,:-11];b=normalized(z['frame'][...,:-11].astype(float))
    ans={};rows={}
    for k in methods:
        y=z[k].astype(float);v=normalized(y[...,:-11])
        def cmp(x,w):
            # No predicted directional change earns zero directional agreement.
            return np.where(np.linalg.norm(w,axis=-1)<1e-7,0.,cos(x,w))
        r=dict(D=cmp(d,v),turn=cmp(delta(d),delta(v)),resD=cmp(d-b,v-b),resTurn=cmp(delta(d-b),delta(v-b)),
           centerD=cmp(center(d),center(v)),centerTurn=cmp(delta(center(d)),delta(center(v))),
           MAE=abs(true[...,-1]-y[...,-1]),opponent=(true[...,-11:-1].argmax(-1)==y[...,-11:-1].argmax(-1)).astype(float),
           gapMAE=abs(true[...,-11:-1]-y[...,-11:-1]).mean(-1),turnNorm=np.linalg.norm(delta(v),axis=-1))
        for a in list(r):
            if r[a].shape[1]==4:
                r[a+'_new']=r[a][:,[1,2]];r[a+'_seen']=r[a][:,[0,3]]
        rows[k]=r
        ans[k]={a:boot(m)for a,m in r.items()}
    for k in methods[:-1]:
        ans['gain_'+k]={a:boot((m-rows[k][a])*(-1 if 'MAE' in a else 1))for a,m in rows['product'].items()}
    ans.update(trueNorm=boot(np.linalg.norm(delta(d),axis=-1)),crossTail=boot(cos(d[:,::2],d[:,1::2])),
        cost=boot(true[...,-1]),trueHits=(Y.argmax(-1)==gold[:,None]).sum(0).tolist(),
        rice=dict(cost=true[example,:,-1].tolist(),pred=z['product'][example,:,-1].tolist(),
        D=rows['product']['D'][example].tolist(),turn=rows['product']['turn'][example].tolist(),
        answer=[colors[i]for i in Y[example].argmax(-1)]))
    np.savez(B/(tg+'_per_object.npz'),**{k+'_'+a:m for k,v in rows.items()for a,m in v.items()})
    return ans
def jac(tg,h):
    A=h['angular'].astype(float);dist=h['distance'].astype(float);carry=h['inherited'].astype(float)
    G=h['gram'].astype(float)
    err=float(abs(A.sum(-1)-dist).max())
    # Only the natural pass composes. Controlled probes reset the seed at every block.
    chain=float(abs(carry[:-1,0]-dist[1:,0]).max())
    assert err<.0001 and chain<.0001 and np.max(h['err'])<.002
    assert abs(carry[:,1]).max()<1e-8 and abs(G[:,1,...,0,:]).max()<1e-7
    A[...,0]-=carry
    # Unnormalised matrices first, then normalize each probe by the sum of branch energies.
    W=G[:,1];trace=np.trace(W,axis1=-2,axis2=-1)
    assert trace.min()>0
    V=W/trace[...,None,None]
    output=dict(closure=err,chain=chain,vjp=float(h['err'].max()))
    for start,stop in bands+[(i,i+1)for i in range(40)]:
        a=slice(start,stop);v=V[a].mean((0,2))
        t=A[a,0].sum(0).mean(1)
        d=dict(turn=[boot(x)for x in t.T],net=boot(t.sum(-1)),rms=boot(t[:,4:].sum(-1)),
             gates=boot(t[:,2:4].sum(-1)),incoming=boot(carry[stop-1,0]),outgoing=boot(dist[start,0]),
             fixedTurn=boot(dist[a,1].mean(0)),energy=[boot(x)for x in np.diagonal(v,axis1=-2,axis2=-1).T],
             crossGU=boot(2*v[:,2,3]),netEnergy=boot(v.sum((1,2))),rice=t[example].tolist())
        for pos in ['end','name']:
            c=h[pos][a,...,0].astype(float)
            vals=c.mean((0,3))
            assert abs(vals[0,:,0]-1).max()<.0001
            d[pos]={k:boot(vv)for k,vv in dict(tail=vals[0,:,1],same=vals[1,:,0],diff=vals[2,:,0],
                sameMinusTail=vals[1,:,0]-vals[0,:,1],sameMinusDiff=vals[1,:,0]-vals[2,:,0]).items()}
        output[f'{start}-{stop-1}']=d
    return output
def main(tg):
    folder=B/(tg[0]+'2')
    for k,h in read(folder/'done.json').items():assert sha(folder/k)==h
    data=np.load(folder/'local.npz');Y=np.load(folder/'scores.npy').astype(float)
    out=dict(jac=jac(tg,data),pred=score(tg,data['D'].astype(float),Y))
    write(B/(tg+'_analysis.json'),out)
    print(tg,out['jac']['0-39']['turn'],out['pred']['product']['D'])
if __name__=='__main__':
    import sys
    for t in sys.argv[1:]or tags:main(t)
