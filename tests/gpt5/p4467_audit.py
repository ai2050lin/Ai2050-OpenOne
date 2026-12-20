"""Verify P4467 on the same machine. Re-score saved outputs, including failed run provenance."""
import csv,time
from threadpoolctl import threadpool_limits
import p4467_panel as p,p4467_natural as n,p4467_trace as tr,p4467_summary as sm
import p4467_forecast as fc,p4467_risk as rk,p4467_botany as bt,p4467_swap as sw,p4467_contrast as sc
import p4467_shared as sh
from p4467_shared import BASE,f64,b,np,check_write,file_sha,Path,read,save,need,src,host,parent
def bf(x):
    bits=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    return ((bits+32767+((bits>>16)&1))>>16).astype(np.uint16)
def trace_check():
    # Rebuild the gallery by explicit cases and compare against the batched lookup.
    rows=read(n.D/'questions.json')['cases'][128:]
    counts={}
    cols=['name','form','order']
    def key(x):return tuple(x[l] for l in cols)
    before=b.data()[0]['cases']
    by={}
    for i,x in enumerate(rows):by.setdefault(key(x),[]).append(i)
    for layer,pos,name in [(27,2,'hs27_join'),(33,3,'hs33_final')]:
        A=f64(sh.field(layer,n.D,'main')[:,pos])
        O=f64(np.concatenate([sh.field(layer,b.r.D,t)[:,pos] for t in ['pilot','main']]))
        for condition,ind in by.items():
            A[ind]-=O[[j for j,x in enumerate(before) if key(x)==condition]].mean(0)
        A/=np.linalg.norm(A,axis=1,keepdims=True)
        C=A@A.T
        total=0
        with np.load(tr.D/'cosines.npz') as f:
            tab=f[name]
        for i,x in enumerate(rows):
            other,=[inds for cond,inds in by.items() if all(a!=v for a,v in zip(cond,key(x)))]
            same,=[j for j in other if rows[j]['symbol']==x['symbol'] and rows[j]['field']==x['field']]
            need(np.max(abs(C[i,other]-tab[i,:112]))<1e-10,'matrix')
            total+=int(C[i,same]>max(C[i,j] for j in other if j!=same))
        need(total==read(sm.D/'conclusion.json')['primary'][name]['joint'],'joint')
        counts[name]=total
    return counts
def risk_check(s):
    # Re-evaluate direct products on every new same-field final, and all ranking hits.
    ix,z=n.zmap()
    X=f64(z[ix[128:,-1]])
    ref=np.load(rk.D/'measure.npz')
    with np.load(p.pr.D/'keys.npz') as f:
        for name in ['common','aliases']:
            err=np.max(abs(f[name]@X.T-ref[name+'_raw'][:,ix[128:,-1]]))
            need(err<1e-9,'direct response')
    with np.load(fc.D/'forecasts.npz') as f:
        H=f['hs33_final_ridge']
    T=ref['aliases'][:,ix[128:,-1],1]
    panel=read(p.D/'panel.json')[8:]
    hit=0;miss=0;violations=0
    with (p.pr.D/'cases.csv').open(encoding='utf-8-sig') as stream:
        old={int(x['index']):float(x['min8']) for x in csv.DictReader(stream) if x['label']=='aliases_merge'}
    for k,i in enumerate(s['endpoints']):
        pred=H[k,i%2::2].reshape(56,8).max(1)
        response=T[k,i%2::2].reshape(56,8).max(1).astype(float)
        chosen=sorted(range(56),key=lambda j:(-pred[j],panel[j]['case_id']))[:7]
        hit+=int(set(np.flatnonzero(response==response.max()))<=set(chosen))
        bad=set(np.flatnonzero(response>.1*old[i]))
        violations+=len(bad);miss+=len(bad-set(chosen))
    summary=read(rk.D/'conclusion.json')['internal']
    row=next(x for x in summary['groups'] if x['label']==summary['primary'])
    need((hit,violations,miss)==(row['hits'],row['above'],row['missed']),'forecast')
    return dict(hits=hit,violations=violations,missed=miss)
def intervention(q):
    rows=q['cases'][128:]
    perm=np.load(sw.D/'donors.npy')
    for i,x in enumerate(rows):
        y=rows[perm[i]]
        need(all(x[a]==y[a] for a in ('field','form','order','name')) and x['symbol']!=y['symbol'],'exchange')
    with np.load(sw.D/'B24.npz') as f:
        H,A,M,R=[f64(f[key]) for key in ['incoming','attention','mlp','recomputed']]
        need(np.array_equal(bf(H+A),f['post']),'post')
    def add(h,a,m):return bf(f64(bf(h+a))+m)
    states=dict(base=add(H,A,M),att=add(H,A[perm],M),mlp=add(H,A,M[perm]),writes=add(H,A[perm],M[perm]),
                recalc=add(H,A[perm],R),pre=add(H[perm],A,M),all=add(H[perm],A[perm],M[perm]))
    with np.load(sw.D/'hs25.npz') as f:
        for key,V in states.items():need(np.array_equal(f[key],V),key)
    for l in range(25,41):
        with np.load(sw.D/f'hs{l}.npz') as f:
            need(np.array_equal(f['base'],sh.field(l,n.D,'main')[:,3]),'base replay')
    return dict(rows=len(rows),arms=len(states),base_layers=16)
@threadpool_limits.wrap(limits=5)
def main():
    check_write(BASE,2**28)
    log=sh.logger(BASE,600);log('audit',0,12)
    indexes={}
    p.prior()
    for j,mod in enumerate([p,n,tr,sm,fc,rk,bt,sw]):
        plan,q,s=mod.design()
        idx=read(mod.D/'index.json')
        rec=read(mod.PF)
        host.reviewed(plan,mod.ROOT,rec['preflight_id'])
        need(idx['files']==src.inventory(mod.D) and idx['run_id'] is None,'hashes')
        if mod==tr:
            need(file_sha(mod.D/'index.json')==sm.REF and idx['state']=='failed' and 'NameError' in idx['error'],'original')
        else:
            need(idx['state']=='completed','finished')
            score=sc.score if mod==sw else mod.score
            host.write(mod.D,*score(q,s,False),first=False)
            need(src.inventory(mod.D)==idx['files'],'readback')
        indexes[mod.ROOT.name]=dict(plan=rec['plan_sha256'],preflight=rec['preflight_id'],check=file_sha(mod.PF),
             start=idx['start'],end=idx['end'],state=idx['state'],index=file_sha(mod.D/'index.json'))
        log(mod.ROOT.name,j+1,12)
    need(indexes['panel']['end']<indexes['natural']['start'] and indexes['forecast']['end']<indexes['risk']['start'],'timing')
    trr=trace_check();log('gallery',9,12)
    risk=risk_check(s);log('ranks',10,12)
    swaps=intervention(q);log('rebuild',11,12)
    out=dict(verified=True,indexes=indexes,trace=trr,risk=risk,intervention=swaps,
        script=file_sha(Path(__file__)),scope='Same-host technical replay. No independent registration.',
        model=q['snapshot']['model_snapshot'],tokenizer=q['snapshot']['tokenizer_sha256'])
    target=BASE/'verification.json'
    if not target.exists():save(target,out)
    need(read(target)==out,'report');log('done',12,12)
    print(file_sha(target),trr,risk,swaps)
if __name__=='__main__':main()
