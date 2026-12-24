from p4606_train import *
from p4605_bound import maximin
def geom(H,j,z):
    T,P0,all0=split6(j);B=T+3*(1-2*j)
    sd=np.sqrt(H.diagonal());sd[sd==0]=1
    C=H/sd[None]/sd[:,None];c=C[np.ix_(T,T)]
    same=z[:,None]==z[None];x=batch6('XY',0);batch=x[:,None]==x[None]
    off=~np.eye(len(x),dtype=bool)
    k=C[T,B]
    res=dict(near=float(k.mean()),nearAlt=float(C[T,B+N].mean()),ownAlt=float(C[T,T+N].mean()),
             within=float(c[same&off].mean()),across=float(c[~same].mean()),
             crossBatchSame=float(c[(~batch)&same].mean()),crossBatchOther=float(c[(~batch)&(~same)].mean()),
             rank=float(np.trace(c)**2/np.sum(c**2)),gain=float(sd[T].mean()),protected=float(sd[np.r_[P0,P0+N]].mean()))
    for key,ids in [('free',None),('one',P0),('two',np.r_[P0,P0+N])]:
        h=c.copy()
        if ids is not None:
            a=C[np.ix_(T,ids)]
            h-=a@np.linalg.solve(C[np.ix_(ids,ids)],a.T)
        need(np.linalg.eigvalsh(h).min()>0,'metric')
        q=maximin((h+h.T)/2)
        res[key]=float(q['lo']);res[key+'Gap']=float(q['hi']-q['lo'])
    return c,res
def summarize(tag,partial):
    ld=V6/tag/'local'if partial else ok6(tag)
    hist=jsonread(ld/'progress.json');points=np.load(ld/'points.npz')
    z=ids5()[2]
    res={};cache={}
    for k in steps6():
        for j in (0,1):
            key=k+str(j);w=hist[key];trace=[]
            for i,v in enumerate(w['visits']):
                H=points[f'{i}_{key}_H']
                m=(j,hashlib.sha256(H.tobytes()).hexdigest())
                if m not in cache:cache[m]=geom(H,j,z)
                c,R0=cache[m];r=R0.copy()
                if not i:base=c
                a=v['choice'];r.update(trial=int(a),change=float(np.linalg.norm(c-base)/np.linalg.norm(base)))
                if a>=0:r.update(v['trials'][a])
                trace.append(r)
            print(key,np.round([[s['near'],s['across'],s['one'],s['two']]for s in trace],4).tolist())
            res[key]=trace
    if not partial:save(V6/'geometry.json',res)
if __name__=='__main__':summarize(sys.argv[1],len(sys.argv)>2)
