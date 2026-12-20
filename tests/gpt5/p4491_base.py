"""P4491. One exposed assay. Lock analysis to the parent inventory."""
from p4490_base import *
import p4490_base as priorbase,p4490_relay as relay,p4490_alias as alias,p4490_units as units
import p4490_precision as prec,p4490_rivals as rivals
BASE=priorbase.BASE.parent/'p4491'
REF91='e48df2cc563e76d54d208adfbb97a48ad18a162f7e607f57bd812adcc4a45b2f'
SCRIPTS=['p4490_relay.py','p4490_alias.py','p4490_units.py','p4490_precision.py','p4490_rivals.py',
         'p4490_verify.py','p4490_final.py','p4491_base.py']
def plan91(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=plan90(entry,key,title,hyp,method,rule,dict(parent90=REF91,**settings),SCRIPTS+list(extra),gpu)
    plan['title']=plan['title'].replace('P4490','P4491')
    k='p4491-'+key
    plan['dataset'].update(id=k,exposure='P4490 exposed 47 dev genera, 85 evaluation genera in 44 other families. Old and profile wording. No new species.')
    plan['analysis']['method_version']=k+'-v1'
    plan.update(objective=hyp,alternatives='词形、同属共享、部位主效应、查询携带物名、总注意力强度、归一化、精度和算子实现。')
    validate_plan(plan)
    return plan,q,s
def prior91():
    need(file_sha(priorbase.BASE/'complete.json')==REF91,'P4490')
    ix=read(priorbase.BASE/'complete.json')
    need(file_sha(HERE/'p4490_final.py')==ix['script'],'final')
    prior90()
    for mod in [alias,relay,units,prec,rivals]:
        st=ix['stages'][mod.ROOT.name]
        need(file_sha(mod.D/'index.json')==st['index'] and file_sha(mod.PF)==st['receipt'] and
             src.inventory(mod.D)==read(mod.D/'index.json')['files'],'prior '+mod.ROOT.name)
def observed():
    x=np.load(effect.D/'scores.npy')
    return center(x[:,0])-center(x[:,2])
def labelsets(q):
    _,rows=contract(q)
    old=[v for v in lines(rivals.D) if v['method']=='V']
    need([r['taxon'] for r in old]==[r['taxon'] for r in rows[188:528:2]],'order')
    a=np.array([bool(r['hit']) and not r['token'] for r in old])
    b0=np.array([not r['local'] and r['outside'] for r in old],bool)
    s=np.array([bool(r['stable']) for r in old])
    need((a.sum(),b0.sum(),s.sum())==(30,20,42),'subset')
    return dict(unshared30=a,near20=b0,known42=s)
def bothways(M):
    # For every queue entry compute all competing-name ranks. Labels used only for evaluation.
    v=np.arange(len(M))
    def direction(A):
        B=A.copy();np.fill_diagonal(B,-np.inf)
        opp=B.argmax(1)
        gap=A.diagonal()-B[v,opp]
        top=(B>=B.max(1,keepdims=True)-1e-12).sum(1)==1
        return gap,opp,top
    g,p0,t=direction(M);h0,w,u=direction(M.T)
    return np.minimum(g,h0),np.stack([p0,w],1),np.stack([t,u],1)
def datasets(x):
    # maps part-specific cases to one 2d vector per independent name
    return x.reshape(-1,2,4,x.shape[-1]).transpose(0,2,1,3).reshape(-1,2*x.shape[-1])
def matrix(x):
    z=datasets(x)
    U=pair.unit(z-z[:188].mean(0))
    return [U[paired_rows(i)][::2]@U[paired_rows(i)][1::2].T for i in range(2)]
def aggregate(a,f):
    x=a.reshape(85,-1)
    return ratio(x.sum(1),np.full(85,x.shape[1]),f)
def rollpoint(q):
    keep,ix,si,pos=slots(q)
    p,n=al.parts(q)
    for h0 in HEAD:
        raw=np.load(rec.D/f'head{h0}.npz')
        k=f64(raw['k']);w,pi,V,temp,m,m0,Q=packet(h0,q)
        sw=np.arange(TOTAL)^4
        for a in (k,V,temp):
            need(np.array_equal(a[sw],a),'future part')
        yield h0,(k,w,pi,V,temp,m,m0,Q)
