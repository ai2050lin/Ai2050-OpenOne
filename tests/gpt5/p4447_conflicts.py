"""Exact guard-family attribution for fixed-scale, pooled, local linear writes.
No observations, model, credentials or network here. Labels define constraints.
"""
from fractions import Fraction as F
from itertools import product
import math
import numpy as np
import p4441_write_bounds as bounds
import p4446_whole as whole

GROUPS=('other_part','whole','other_named','anonymous')
ALL=(1<<len(GROUPS))-1
BUDGET=16
EPS=F(1,10)

def require(ok,why):
    if not ok:
        raise ValueError(why)

def layout(rows):
    """Check labels and pairing. No whole item ever has a colour gold here."""
    keys={}
    by_name={}
    for i,r in enumerate(rows):
        item,form,order,role=[r[x] for x in ('item','form','order','role')]
        key=item,form,order,role
        require(key not in keys and r['case_id']==f'{item}:{form}:{order}:{role}','case alignment')
        require((r['gold']==-1 if item<0 or role==2 else 0<=r['gold']<11),'invalid or missing colour label')
        require(by_name.setdefault(r['noun'],item)==item,'ambiguous noun')
        keys[key]=i
    expected=set(product(range(20),range(2),('NP','PN'),range(3)))
    expected.update(product([-1],range(2),('NP','PN'),range(2)))
    require(keys.keys()==expected and len(by_name)==21 and len(set(by_name.values()))==21,'panel identity')
    return keys,by_name

def partition(rows,item,role):
    require(0<=item<20 and role in (0,1),'unknown fact')
    code=[]
    for r in rows:
        if r['item']==-1:k=8
        elif r['item']!=item:k=4
        elif r['role']==2:k=2
        elif r['role']!=role:k=1
        else:k=0
        code.append(k)
    require([code.count(k) for k in (0,1,2,4,8)]==[4,4,4,228,8],'guard coverage')
    return np.array(code,dtype=np.int8)

def normalize(x):
    x=np.asarray(x,dtype=np.float64)
    require(x.ndim==2 and x.size and np.isfinite(x).all(),'matrix')
    peak=float(np.abs(x).max())
    denom=2.**math.ceil(math.log2(peak)) if peak else 1.
    return x/denom,denom

def groups(mask):
    return [s for i,s in enumerate(GROUPS) if mask&(1<<i)]

def solve_case(x,code,mask,proof=None):
    """Never change the training divisor between masks. The null row imposes no guard."""
    require(type(mask) is int and 0<=mask<=ALL and code.shape==(len(x),)
            and set(map(int,code))=={0,1,2,4,8},'bad constraint index')
    t=x[code==0]
    p=x[(code&mask)!=0] if mask else np.zeros((1,x.shape[1]))
    if proof is None:
        cert,raw=bounds.solve(t,p,BUDGET,EPS)
    else:
        raw=proof
        cert=bounds.verify(t,p,**raw,budget=BUDGET,leak=EPS)
    a,j,w=bounds.best_coordinate(t,p,BUDGET,EPS)
    require(a<=cert.upper,'coordinate exceeds dual')
    return dict(mask=mask,groups=groups(mask),guards=int(np.count_nonzero(code&mask)),
                joint=cert.record(),single=dict(index=j,weight=str(w),gain=str(a),
                status='witness' if a>=1 else 'excluded')),raw

def certify(records,method):
    """Infer only by subset monotonicity. Keep every incomparable minimum.
    A conflict is minimal iff all proper subsets have feasible witnesses.
    Unresolved subsets cannot turn a failed superset into a minimal conflict.
    """
    require(len(records)==ALL+1 and {r['mask'] for r in records}==set(range(ALL+1)), 'incomplete masks')
    by={r['mask']:r[method]['status'] for r in records}
    require(set(by.values())<={'witness','excluded','unresolved'},'unrecognized decision')
    known={}
    for m in by:
        yes=[k for k in by if k&m==m and by[k]=='witness']
        no=[k for k in by if k&m==k and by[k]=='excluded']
        require(not(yes and no),'contradiction across nested guards')
        known[m]='witness' if yes else 'excluded' if no else 'unresolved'
    excluded=[m for m in sorted(by) if known[m]=='excluded']
    minimal=[m for m in excluded if all(known[m^(1<<i)]=='witness' for i in range(4) if m&(1<<i))]
    pending=[m for m in excluded if m not in minimal and not any(k!=m and k&m==k for k in excluded)]
    return dict(minimal_masks=minimal,conflicts=[groups(m) if m else ['target_or_budget'] for m in minimal],
                uncertain_minima=pending,undecided=[m for m in sorted(by) if known[m]=='unresolved'],
                full=known[ALL],proved_by_inclusion={str(m):known[m] for m in sorted(by) if known[m]!=by[m]})

def whole_triads(x,keys):
    for item,form,order in product(range(20),range(2),('NP','PN')):
        i,j,k=[keys[item,form,order,r] for r in range(3)]
        for role,(a,b) in enumerate(((i,j),(j,i))):
            cert=whole.exclude(x[a],x[b],x[k],BUDGET,EPS)
            if cert is not None:
                require(whole.verify(x[a],x[b],x[k],cert,BUDGET,EPS),'failed exact check')
            yield dict(item=item,form=form,order=order,role=role,indices=[a,b,k],
                       result=cert.record() if cert else None)

def diagnose(x,code,full_raw,tick=None):
    """Reuse full-pool P4441. Reuse smaller exclusions at every superset.
    The propagated bounds are certificates, not claims of a new optimum.
    """
    full,_=solve_case(x,code,ALL,full_raw)
    full['source']='P4441_pool'
    records={ALL:full}
    proofs={ALL:full_raw}
    for m in sorted(range(ALL),key=lambda k:(k.bit_count(),k)):
        smaller=[k for k,r in records.items() if k&m==k and r['joint']['status']=='excluded']
        if full['joint']['status']=='witness':
            # The same primal remains feasible, including its original scaling.
            # verify() can choose a larger feasible scale. No claim of optimality.
            raw=dict(v=full_raw['v'],alpha=full_raw['alpha'],
                     beta=np.zeros(max(1,int(np.count_nonzero(code&m)))))
            source='witness_from_full'
        elif smaller:
            k=min(smaller)
            beta=np.zeros(len(code))
            if k:
                beta[(code&k)!=0]=proofs[k]['beta']
            raw=dict(v=proofs[k]['v'],alpha=proofs[k]['alpha'],beta=beta[(code&m)!=0])
            source='exclusion_from_'+str(k)
        else:
            raw=None
            source='solve'
        r,v=solve_case(x,code,m,raw)
        require(source=='solve' or r['joint']['status']==('witness' if source=='witness_from_full'
                else 'excluded'),'propagated proof changed')
        r['source']=source
        records[m],proofs[m]=r,v
        if tick:tick()
    rows=[records[k] for k in range(ALL+1)]
    report={method:certify(rows,method) for method in ('joint','single')}
    return rows,report,proofs
