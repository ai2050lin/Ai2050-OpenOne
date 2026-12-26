from p4638_dynamic import *
def run(doc):
    p=valid('grad1');pp,ids,order=rows38(doc);A,B=sources(I),sources(L)
    rows=[j for i,k,z in pp for j in [i,i+1,k,k+1]]
    _,last=inp([doc['rows'][j] for j in rows for q in (0,1)]);del _
    last=last.repeat(2)
    h=dev(np.stack([t[j][0]for j in rows for t in (A,B)])).repeat(2,1,1)
    g=np.stack([u[j][1]for j in rows for u in (A,B)]).reshape(-1,8,10,22,1024)
    keys=[order[i]for i in rows]
    X=np.load(p/'X.npy')[keys].reshape(42,176,5120).astype('d')
    old=np.load(p/'Y.npy')[keys].reshape(-1,8,11).astype('d')
    cap=read(I/'dynamic1/info.json')['audit'][0]['cap']
    errors=[]
    def solve38(i,y,grad,alias):
        u,err=fit(X[i],grad,y,old[i],alias);errors.append(err)
        return u
    def project(i,v):return rescale(v,X[i],min(cap,calc(v,X[i])))
    init=[]
    for j in range(84):
        i=j%42
        init.append(project(i,solve38(i,old[i],g[i],j>=42)))
        if j%12==0:s.log('dual start '+str(j),6+j//4)
    del g
    U=np.array(init)*.5
    y,g=differentiate(h,last,list(X)*2,U,1)
    end=[];pred=[]
    for j in range(84):
        i=j%42;u=project(i,U[j]+solve38(i,y[j],g[j],j>=42))
        end.append(u);pred.append(contrastW(y[j])+apply_grad(u-U[j],X[i],g[j]))
        if j%12==0:s.log('dual adjust '+str(j),78+j//4)
    # Controls rescale the static direction to the actual dynamic update length.
    pack=np.asarray([[end[i],rescale(init[i],X[i],calc(end[i],X[i])),init[i],end[i+42]] for i in range(42)],dtype='f')
    norm=np.array([[calc(u,x) for u in us]for x,us in zip(X,pack)])
    assert abs(norm[:,0]-norm[:,1]).max()<.0002 and np.isfinite(norm).all()
    assert not pack[:,:3,44:88].any()
    np.savez(s.out/'adapters.npz',X=X.astype('f'),U=pack)
    np.savez(s.out/'path.npz',start=old,mid=y,pred=pred)
    write(s.out/'info.json',dict(panel=pp,sha=sha(s.out/'adapters.npz'),norm=norm.tolist(),cap=cap,err=max(errors),arms=['dynamic','matched','static','explicit']))
if __name__=='__main__':launch(run)
