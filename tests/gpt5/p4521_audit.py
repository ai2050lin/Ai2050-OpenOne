"""Check every receipt and use explicit disjoint prompts, direct token IDs and QR for key results."""
from p4521_select import *
from scipy.linalg import solve_triangular
def audit21():
    q=prior21()
    roots=[V21,M21,A21,ROOT21/'reference',P21,U21,ROOT21/'spelling',O21,G21,C21,B21,K21]
    stages={r.name:check21(r)for r in roots}
    for r in roots:
        p0=read(r/'offline_plan.json')
        need(p0['snapshot']==q['snapshot']and p0['supplement']==H20 and all(stages[k]==v for k,v in p0['inputs'].items()),'link')
        need(all(file_sha(ROOT21.parent/k)==v for k,v in p0['assets'].items()),'assets')
    m,z,f,p,h,tr,te=data21()
    V=np.load(V21/'local/panel.npz')
    labels=q['design']['choices'];a=V['pairs'];i,j=a.T
    X=z[f,:11].astype(float)
    delta=X[i]-X[j];delta-=delta.mean(3,keepdims=True)
    sq=np.mean(delta**2,(1,2,3))
    cross=[];same=[]
    for t in range(2):
        for b0,d in itertools.permutations(range(5),2):
            sig=delta[:,t,b0]
            cross.append((sig*delta[:,1-t,d]).mean(1))
            same.append((sig*delta[:,t,d]).mean(1))
    raw=np.stack([sq,np.mean(same,0),np.mean(cross,0)],1)
    error=float(abs(raw-V['all11'][:,:3]).max());need(error<1.e-9,'cross')
    gen=np.array([m['a'][u]['genus']for u in i])
    values=sum(raw[gen==g].mean(0)for g in sorted(set(gen)))
    r=readcsv16(V21,'pairs.csv')[0];shared=values[2]/values[0]
    need(abs(shared-float(r['shared']))<1.e-10,'genus')
    # Explicit 20 ordered frame comparisons for each original species pair.
    d0=np.mean([delta[:,0,k]for k in range(5)],0)
    alpha=book(A21)['scales']['science_common']
    pred=(5*d0[:,None]-delta[:,0])/4*alpha
    t=delta[:,1];den=(t*t).mean((1,2));err=np.square(pred-t).mean((1,2))
    R=1-sum(err[gen==g].mean()for g in sorted(set(gen)))/sum(den[gen==g].mean()for g in sorted(set(gen)))
    r=next(x for x in readcsv16(A21,'pairs.csv')if x['mode']=='otherFour' and x['source']=='science'and x['target']=='common')
    need(abs(float(r['R'])-R)<1.e-9,'prediction')
    # Whole-vocabulary winner, excluding ties. Check token coverage rather than argmax over color groups.
    items,qs,rows,ref,ids,combined=stack21(q)
    results=np.load(C21/'local/panel.npz');new=results['additional']
    need(np.array_equal(combined,results['z'][new]),'answers')
    y=results['labels'][new];stable=[]
    for c,b1 in zip(y,combined):
        stable.append(all(int(v[11]) in labels[c] and v[13]>v[14] for v in b1.reshape(-1,16)))
    need(sum(stable)==52 and len(ids)==64,'ten')
    neighbors=[(j,k)for j,k in itertools.combinations(range(len(ids)),2)if items[ids[j]]['family']==items[ids[k]]['family'] and items[ids[j]]['genus']==items[ids[k]]['genus'] and y[j]==y[k]]
    accepted=[(j,k)for j,k in neighbors if stable[j]and stable[k]]
    need(len(accepted)==48 and len(neighbors)==64,'eligible')
    need(len(set(items[ids[j]]['genus']for j,k in accepted))==19,'genera')
    panel=np.load(K21/'local/panel.npz')
    # The experiment groups by family and genus. The independent enumeration follows screen order.
    need(sorted(map(tuple,panel['pairs'].tolist()))==neighbors,'joins')
    checks0=readcsv16(K21)
    need(len(checks0)==len(neighbors)*8 and all(x['A']==items[ids[j]]['taxon'] and x['B']==items[ids[k]]['taxon']
        for x,(j,k) in zip(checks0,panel['pairs'].tolist()*8)),'case order')
    # The old four rows per species can be nearly collinear. Use thin QR instead of normal equations.
    stats={}
    for l in [27,34]:
        fn=f'hs{l}.npy'
        A=po.load15(qs,l).reshape(-1,2,2,4,5120)[ids,:,:,3]
        Z=B17(A.reshape(-1,5120)).astype(float);Z/=np.sqrt((Z**2).sum(1))[:,None]
        Q,T=np.linalg.qr(Z.T,mode='reduced');Y=np.repeat(np.eye(len(ids)),4,axis=0)
        key=Q@solve_triangular(T.T,Y,lower=True)
        stored=panel[str(l)+'_dualWeights']
        rel=float(np.linalg.norm(key.T-stored)/np.linalg.norm(key))
        rs=np.load(D21/fn,mmap_mode='r');source=np.load(RD/fn,mmap_mode='r')
        data=[];index=0
        for row in rows:
            if row['old']<0:data.append(rs[index,3]);index+=1
            else:data.append(source[row['old'],3])
        ext=join16(m,l)
        data+=list(ext[f[te][:,:,[2,3,4]],3].transpose(0,2,1,3).reshape(-1,5120))
        W=B17(np.stack(data)).astype(float);W/=np.linalg.norm(W,axis=1,keepdims=True)
        v=(W@key).T.reshape(len(ids),len(ids)+len(te),6)
        dev=float(abs(v-panel[str(l)+'_dual'].reshape(v.shape)).max())
        need(index==382 and rel<1.e-7 and dev<1.e-7,'QR')
        def passes(j,k):
            return v[j,j].min()>=.5 and np.max(abs(v[j,k]))<=.1
        local=[(j,k)for j,k in accepted if passes(j,k) and passes(k,j)]
        all0=[(j,k)for j,k in local if all(np.max(abs(np.delete(v[u],u,axis=0)))<=.1 for u in [j,k])]
        stats[str(l)]=dict(delta=dev,rel=rel,local=len(local),full=len(all0))
    need(stats['27']['local']==0 and stats['34']['local']==1 and stats['34']['full']==0,'guards')
    source=readcsv16(M21)
    need(len(source)==5653 and sum(bool(x['fruit'])for x in source)==231 and sum(x['corroborated']=='True'for x in source)==4,'materials')
    checks=dict(maxMomentError=error,shared=float(shared),R=float(R),species=sum(stable),pairs=len(accepted),QR=stats)
    out=dict(phase=4521,scope=MODE15,receipt=None,stages=stages,parent=P20HASH,supplement=H20,
        code={k.name:file_sha(k)for k in sorted(HERE.glob('p4521_*.py'))},checks=checks,
        limits='Local audit on one machine only. Conditional completion, 382 missing frames plus two reused. External readouts only. No new edits or causal interventions.')
    path=ROOT21/'audit.json'
    if not path.exists():save(path,out)
    need(read(path)==out,'audit drift')
    print(parent.now(),file_sha(path),checks,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit21()
