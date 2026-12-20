"""P4492. Freeze the identity-only terminal write and audit the two lexical donors."""
from p4491_base import *
import p4491_base as old91,p4491_factor as fac,p4491_matched as match,p4491_joint as joint
BASE=old91.BASE.parent/'p4492'
REF92='bf36c0782dc9d19124bce421f4b0e7c6b1d2e311fc991dcf49e9ffa62629eed5'
EX92=['p4491_joint.py','p4491_round.py','p4491_factor.py','p4491_verify.py','p4491_transfer.py',
      'p4491_matched.py','p4491_final.py','p4492_base.py']
def plan92(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=plan91(entry,key,title,hyp,method,rule,dict(parent91=REF92,**settings),EX92+list(extra),gpu)
    plan['title']=plan['title'].replace('P4491','P4492')
    k='p4492-'+key
    plan['dataset'].update(id=k,exposure='P4491 same exposed observations. 170 species in 85 genera, 44 families. Matched donor correction applies.')
    plan['analysis']['method_version']=k+'-v1'
    plan.update(objective=hyp,alternatives='部位共性、查询强度、词形、已含物名的自然接收态、恒等残差、后段放大、舍入与自然干预强度。')
    validate_plan(plan)
    return plan,q,s
def prior92():
    need(file_sha(old91.BASE/'complete.json')==REF92,'P4491')
    r=read(old91.BASE/'complete.json')
    need(file_sha(HERE/'p4491_final.py')==r['script'] and file_sha(old91.BASE/'audit.json')==r['source'],'P4491 audit')
    prior91()
    for k,st in r['stages'].items():
        d=old91.BASE/k/'local'
        need(file_sha(d/'index.json')==st['index'] and src.inventory(d)==read(d/'index.json')['files'] and
             file_sha(d.parent/'preflight.json')==st['receipt'],'inventory '+k)
def cases92(q):
    contract(q);rows=q['cases'][DEV:]
    for i,t in enumerate(rows):
        for j in [1,2,3,4]:
            r=rows[i^j]
            need(t['genus']==r['genus'] and (t['name']==r['name'])==(j%2==0) and
                 (t['field']==r['field'])==(j!=4) and (t['taxon']==r['taxon'])==(j in [1,4]),'semantic donor')
    need(np.array_equal(np.load(match.D/'donors.npy'),np.arange(len(rows))[:,None]^np.arange(1,4)),'matched')
    return rows
def fixed(q):
    data=[]
    for l in HEAD:
        # Each length has two developer profiles. No dependence on evaluation sibling or opposite response.
        a=packet(l,q)
        _,pi,V,T,_,m0,_=a
        p,n=al.parts(q);weights=m0[:,:1]*pi[:,0]
        w=np.zeros_like(weights)
        for count in np.unique(n):
            rows=n==count
            by=[]
            for v in range(2):
                u=weights[rows&(p==v)]
                need(np.all(u==u[0]),'length')
                by.append(u[0])
            w[rows]=np.mean(by,0)
        x=(w[:,:,None]*(V-T)).sum(1)[DEV:]
        orig=np.load(fac.D/f'd{l}.npy')[fac.idx('devNoPart')-3]
        need(np.allclose(x,orig,atol=1e-7,rtol=1e-6) and np.array_equal(orig,orig[np.arange(len(x))^4]),'fixed')
        data.append(orig)
    return np.concatenate(data,1).astype(float)
def theta(mode,key='devNoPart'):
    y=center(np.load(fac.D/'scores.npz')[mode])
    return y[:,1]-y[:,fac.idx(key)]
def bypart(x):return x.reshape(85,2,-1)[:,0]-x.reshape(85,2,-1)[:,1]
def metrics(y,p,c,f):
    return dict(**stats(y,p,c,f),part=fitstat(bypart(y),bypart(p),bypart(c),f))
def rowslice(i):return slice(i*HOLD,(i+1)*HOLD)
