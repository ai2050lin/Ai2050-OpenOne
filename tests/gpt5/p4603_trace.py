"""Decompose reverse sensitivity and the signed interaction by both positions."""
from p4603_forecast import *
def trace(tag):
    doc=material62();dr=sealed63(tag);pairs=doc['pairs'];n=len(pairs);W=doc['width']
    q=np.load(E/'plan.npz')
    # Adjoint power aggregated over the four withheld alias prompts.
    pw=np.load(dr/'power.npy').astype(float).reshape(20,5,n,16,4)[:,:,:,receivers].mean(3)
    need(abs(pw[1:,3]-pw[:-1,0]).max()<1e-4,'telescoping')
    z=np.load(dr/'grams.npz');A=z['A'].astype(float);D0=z['D'].astype(float)
    labels=[]
    for r in doc['rows']:
        seq=np.zeros(W,int);seq[r['start']:r['end']]=1;seq[r['end']:len(r['ids'])-1]=2;seq[len(r['ids'])-1]=3
        labels.append(seq[(len(r['ids'])-1-np.arange(W))%W])
    lab=np.eye(4)[np.stack(labels).reshape(n,16,W)]
    parts=np.einsum('nrsij,nrib,nsjc->nrsbc',A*D0,lab[:,receivers],lab[:,use],optimize=True)
    dz=np.einsum('nrsbc,knas->knarbc',parts,q['coef'])
    dz[:,:,1]=dz[:,:,1][:,:,[1,0,3,2]]
    need(np.max(abs(dz.sum((-1,-2))-q['oracle'][...,receivers]))<.001,'position replay')
    gapmatrix=(dz[:,:,:,0]-dz[:,:,:,1]+dz[:,:,:,2]-dz[:,:,:,3])/2
    stats={}
    for g in (85,98):
        f=Families(pairs,g)
        def avg(x):return np.mean([x[m].mean(axis=0)for m in f.idx],axis=0)
        p=avg(pw.transpose(2,0,1,3));tot=p[:,3].sum(-1)
        windows=[]
        for a,b1 in [(0,6),(6,12),(12,20)]:
            t0=p[a:b1];before=t0[0,3].sum();after=t0[-1,0].sum()
            windows.append(dict(layers=[a+20,b1+19],energyRatio=float(before/after),attOverMlp=float(t0[:,2].sum()/t0[:,1].sum()),
                inputShare=(t0[0,3]/before).tolist(),outShare=(t0[-1,0]/after).tolist(),
                attByPos=(t0[:,2].sum(0)/t0[:,2].sum()).tolist(),mlpByPos=(t0[:,1].sum(0)/t0[:,1].sum()).tolist()))
        out=dict(windows=windows,depth=list(range(20,40)),inputShare=(p[:,3]/tot[:,None]).tolist(),energy=tot.tolist(),
            attPower=p[:,2].sum(-1).tolist(),mlpPower=p[:,1].sum(-1).tolist())
        for j,name in enumerate(methods):
            m=gapmatrix[j];total=m.sum((-1,-2));last=m[:,:,3,3]
            out[name]=dict(matrix=avg(m.mean(1)).tolist(),absMatrix=avg(abs(m).mean(1)).tolist(),
                signed=f.avg(total),ms=f.avg(total**2),lastOnlyError=f.avg((total-last)**2),withoutLastError=f.avg(last**2),
                nameRemovedError=f.avg((m[:,:,1,:].sum(-1)+m[:,:,:,1].sum(-1)-m[:,:,1,1])**2))
        stats[str(g)]=out
    save(E/'trace.json',stats)
    np.savez(E/'positions.npz',components=dz,J=gapmatrix)
    print('trace',sha(E/'trace.json'))
if __name__=='__main__':trace(sys.argv[-1])
