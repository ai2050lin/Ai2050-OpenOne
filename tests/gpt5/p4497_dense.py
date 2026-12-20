"""Re-use the uncontaminated dense calculations only. Do not change the parity threshold."""
from p4497_forecast import *
import p4497_forecast as failed,p4494_verify as av
ROOT=BASE/'dense';PF=ROOT/'preflight.json'
BAD='3cbdad3870d94d34621a1fef0bdb4db3112d3b06a40e4286aabb0bcef9c29318'
def prior():
    failed.prior();av.bad(failed,BAD,'parity')
def design():
    plan,q,s=plan97(__file__,'dense','隔离稀疏复现误差后独立核验完整预报与单层名单',
       '仅精算部分的复现误差会随深度积累。未依赖它的完整计算和 B11 单层名单仍可单独验收。',
       '原预报保持失败。完整精算仅用自身和自然分支计算，逐层部分精算的最后四组整体排除，追踪偏离。',
       'No GPU rerun. Use forecast files only. Apply same <.001 relative control to dense (first 15) '
       'alone. Quarantine last four sparse estimates even on near pass. Check disjoint unit lists, '
       'balance, four-cell QK x V >.30 gain>=.10 lower>0 over quadratic V and native single/cross '
       'both panels. Record sparse discrepancy only. No causal unit data yet. 4000 family draws seed4475. CPU 900s 72MiB.',
       dict(failed=BAD,kept=KEYS[:15],excluded=KEYS[15:]),['p4497_precision.py','p4497_pool.py','p4497_forecast.py','p4494_verify.py'])
    plan['acquisition']['capture'].update(targets=['B11/U7112','B28/H6','B30/H5'])
    validate_plan(plan);return plan,q,s
def run(q,s):save(ROOT/'local/source.json',dict(grid=digest(q),failed=BAD))
D=ROOT/'local'
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    with np.load(failed.D/'units.npz') as z:
        stats=z['stats']
        need(np.array_equal(z['sizes'],panel(q)[1]) and np.array_equal(z['fixed'],fixed()),'roster')
        ids=z['ids'];need(len(ids)==panel(q)[1].sum() and ids.max()<W,'token sets')
    x=np.load(failed.D/'estimate.npy').astype(float)
    prev=np.load(pr.D/'estimate.npy').astype(float)
    need(not read(failed.D/'source.json')['invalid'],'finite')
    errs=[rel(x[:,idx(i)],prev[:,pr.idx(k)]) for i,k in [('joint','joint'),('sparse','second1024')]]
    need(errs[0]<.001 and errs[1]>.001,'parity '+str(errs))
    need(np.all(np.diff(np.sort(ids[:,1:2049],axis=1),axis=1)>0) and np.all(ids[:,0]!=U),'unique')
    e=np.load(failed.D/'energy.npy')
    ref=np.load(pr.D/'energy.npy')
    diff=np.linalg.norm(x[:,idx('sparse')]-prev[:,pr.idx('second1024')],axis=-1)
    trajectory=[rel(z[:,idx('sparse')],v[:,pr.idx('second1024')]) for z,v in zip(e,ref)]
    result=dict(replication=errs,balance=balance(stats),sparseEnergy=trajectory,sparseExcluded=True);tab=[];out=[]
    a,bv,c,co=pc.source();J=ft.fixedJ();f=fam(q)
    def interaction(name,key):
        return x[:,idx(name)]-x[:,idx(key+'noV')]-x[:,idx(key+'noW')]+x[:,idx(key+'noAtt')]
    quad=fc.interact(a,'weight_value')[1]
    for name,key in [('joint','')]:
        est=interaction(name,key);res=result[name]={}
        for mode,val in [('V',bv),('native',co['native']),('tail32',co['tail32'])]:
            truth=fc.interact(val,'weight_value')[1]
            y,z=(est,quad) if mode=='V' else (J(est),J(quad))
            r=res[mode]=measure(truth,y,z,f)
            for fr,forms in r.items():
                for metric,v in forms.items():
                    out.append(dict(arm=name,mode=mode,frame=fr,metric=metric,R=v['R'][0],lower=v['R'][1],
                         quad=v['simple'][0],gain=v['gain'][0],low=v['gain'][1],
                         win=bool(v['R'][0]>.30 and v['gain'][0]>=.10 and v['gain'][1]>0)))
    for i,v in enumerate(crosscheck(q)):
        tab.append(dict(case=v['case_id'],sparseDiscrepancy=float(diff[i]),**{key:float(np.linalg.norm(x[i,idx(key)]-x[i,0])) for key in TEST[1:]}))
    return result,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
