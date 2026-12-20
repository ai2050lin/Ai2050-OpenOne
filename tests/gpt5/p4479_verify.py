"""P4479 readback, all five inventories, quantitative closure on source-specific interventions."""
import p4479_joint as joint
import p4473_verify as audit, p4479_causal as flow
from p4479_causal import (gpu,I,ARMS,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE,LAST,need,read,save,
    check_write,file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center)
def check_family():
    q=dataset(fresh);a,ix,jx=t0.rows0(q)
    fam=np.array([v['family'] for v in a[::4]])
    labels=np.array([t0.fold(k) for k in fam]);folds=[]
    methods=read(t0.D/'columns.json')
    T=np.load(t0.D/'features.npz')
    total=0.;count=0
    for z in range(5):
        i=np.flatnonzero(labels[:340]!=z);j=np.flatnonzero(labels==z)
        need(not set(fam[i])&set(fam[j]),'family')
        folds.append([len(i),len(j)])
        for k,keys in methods.items():
            F=np.stack([T[col] for col in keys],2)
            train=F[i][:,i]
            mu=train.mean((0,1));sd=np.maximum(train.std((0,1)),1e-9)
            w=np.load(t0.D/'weights.npz')[k][z]
            y=np.load(t0.D/'scores.npz')[k][j]
            estimate=np.einsum('nmd,d->nm',F[j]-mu,w[:-1]/sd)+w[-1]
            total=max(total,float(abs(estimate-y).max()));count+=y.size
    need(total<1e-6,'alias projection')
    v=np.load(t0.D/'organ.npz')
    for mod,k in [(fresh,'field'),(sent,'sentence')]:
        x=audit.bits(np.load(mod.D/'main_hs28.npy',mmap_mode='r')[:,-1]).astype(float)
        y=audit.bits(np.load(mod.D/'pilot_hs28.npy',mmap_mode='r')[:,-1]).astype(float)
        side=np.load(lock.D/'part.npz')
        need(abs(.5+(x-y.mean(0))@side['w']-v[k][:,1]).max()<1e-9,'pilot')
    return dict(total=count,maxerr=total,folds=folds)
def check_qkv(q):
    rows=q['cases'];mask=np.load(paths.D/'roles.npy');spots=np.array([64-len(v['ids'])+v['spans']['N'][-1] for v in rows])
    need(np.array_equal(np.load(paths.D/'prefix.npy',mmap_mode='r')[np.arange(len(rows)),spots],
        np.load(sent.D/'main_hs28.npy',mmap_mode='r')[:,0]),'noun end')
    for i,u in enumerate(rows):
        v=rows[(i+340)%680]
        need(u['name']==v['name'] and u['taxon']==v['taxon'] and u['field']!=v['field'],'donor')
        need(u['spans']==v['spans'] and [j for j,(x,y) in enumerate(zip(u['ids'],v['ids'],strict=True)) if x!=y]==u['spans']['P'],'difference')
    mate=gpu.alignment(rows)
    rep={}
    for l in HEAD:
        d=np.load(paths.D/f'qkv{l}.npz')
        hs=audit.bits(np.load(flow.D/f'block{l}.npz')['heads']).astype(float)
        Q=audit.bits(d['q'][:,0]).astype(float)
        K,V=[audit.bits(d[k]).astype(float) for k in ['k','v']]
        def att(k,v):
            qk=np.einsum('id,ijd->ij',Q,k)/np.sqrt(128)
            qk[mask==0]=-np.inf
            probs=np.exp(qk-qk.max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
            return np.einsum('ij,ijd->id',probs,v)
        def test(arm,k,v):
            err=np.linalg.norm(att(k,v)-hs[:,I[arm]])/max(1e-12,np.linalg.norm(hs[:,I[arm]]))
            rep[str(l)+arm]=float(err);need(err<.01,'head parity '+arm)
        test('base',K,V)
        for key,arm in [(2,'N'),(3,'P')]:
            select=mask[:,:,None]==key
            test(arm+('A' if l==28 else 'B'),K,np.where(select,0.,V))
            if l==28:
                k=np.where(select,K[mate],K);v=np.where(select,V[mate],V)
                test('val'+arm,K,v);test('key'+arm,k,V);test('both'+arm,k,v)
    return rep
def check_downstream(q):
    d=np.load(flow.D/'block34.npz')
    bits=lambda X:audit.bits(X).astype(float)
    x=d['x'];g,u,z=[bits(d[k]) for k in ['gate','up','z']]
    raw=np.load(sent.D/'main_address.npz');errs=[]
    for k,v in [('gate',g),('up',u)]:
        w=bits(raw[k+'_row'])
        y=np.vstack([bits(a)@w for a in np.array_split(x,34,axis=0)])
        errs.append(float(np.linalg.norm(y-v)/np.linalg.norm(v)))
    need(max(errs)<.01,'branch')
    for key in ['N','P']:
        g[:,I[key+'G']]=g[:,0];u[:,I[key+'U']]=u[:,0]
    calc=(g/(1+np.exp(-g)))*u
    for key in ['N','P','whole','bothN']:calc[:,I[key+'Z']]=calc[:,0]
    for key in ['N','P']:calc[:,I[key+'only']]=calc[:,I[key]]
    err=float(np.linalg.norm(calc-z)/np.linalg.norm(z));need(err<.01,'product')
    raw_scores=np.load(flow.D/'scores.npy')
    choice=audit.decisions(raw_scores,q)
    need(choice.tolist()==[v['choices'] for v in lines(flow.D)],'decisions')
    pick=np.load(flow.D/'identity.npy');nm=read(lock.D/'names.json')
    ids=np.array([nm.index(r['taxon']) for r in q['cases']])
    w=np.load(ctl.D/'X.npy');W=w[:340]+w[340:]
    # Use all 340 candidate rows for every changed and unchanged question.
    worst=0.
    for j in range(len(ARMS)):
        y=bits(x[:,j])@W.T
        own=y[np.arange(len(y)),ids]
        y[np.arange(len(y)),ids]=-np.inf
        worst=max(worst,float(abs(own-y.max(1)-pick[:,j,1]).max()))
        need(np.array_equal(y.argmax(1),pick[:,j,2]),'identity')
    need(worst<1e-8,'competitor')
    return dict(branch=errs,product=err,choices=choice.size,competitor_error=worst)
@threadpool_limits.wrap(limits=3)
def main():
    check_write(BASE,2**20);stages={};last=''
    for mod in [t0,paths,pred,flow,joint]:
        v=audit.stage(mod);stages[mod.ROOT.name]=v;need(v['start']>last,'sequence');last=v['end']
        plan,q,s=mod.design()
        result,tab,summary=mod.score(q,s,False)
        need(result==read(mod.D/'conclusion.json') and tab==lines(mod.D),'report')
        if summary:src.write_csv(mod.D/'pairs.csv',summary)
    q=dataset(sent)
    for k,x in joint.interventions(q).items():need(np.allclose(x,np.load(joint.D/'repair.npz')[k],atol=1e-10),'repair')
    for k,x in joint.mappings().items():need(np.array_equal(x,np.load(joint.D/'aliases.npz')[k]),'assignment')
    report=dict(stages=stages,code=file_sha(HERE/'p4479_verify.py'),previous=t0.REF,
        bytes=sum(v['bytes'] for v in stages.values()),family=check_family(),qkv=check_qkv(q),downstream=check_downstream(q))
    dest=BASE/'verification.json'
    if not dest.exists():save(dest,report)
    need(read(dest)==report,'replay');print('verified',file_sha(dest))
if __name__=='__main__':main()
