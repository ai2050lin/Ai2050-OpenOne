"""Rational witnesses for unavoidable local interference with limited column support."""
from fractions import Fraction as F
from scipy.optimize import linprog
from p4466_run import (k,BASE,make,execute,np,f64,read,save,need,src,u,NINE,subjects,Path,host)
ROOT=BASE/'witness'
D=ROOT/'local'
PLAN=ROOT/'plan.json'
PF=ROOT/'preflight.json'
RULE=('CPU only, reuse P4464 final products for all 46 directed edits, 23 same-field same-hue pairs. '
 'Target common name form=0 NP required within all eight, no search using paired endpoint. '
 'Guard pool fixed family-disjoint form 0 (384), also within-field separately. '
 'For one column 9998 and frozen nine columns, express target as a linear combination of guard rows. '
 'Find a candidate small L1 by LP, solve again using exact rational arithmetic on its support. '
 'Accept only exact coordinate equalities. For any matrix update supported on those columns '
 'max local norm leakage relative to weakest target >= 1/L1. Bound >.1 rejects that support for '
 'a positive local target and 10 percent limit on the guard set for the fixed linear write, before '
 'product rounding, not for logits or arbitrary nonlinear editing. Missing witnesses inconclusive. '
 'Also evaluate prefix-only alternatives using the same 384 training prompts, not as a synonym for '
 'end protection. Report witness rows. CPU 900s, 1GiB. Development data only.')
def design():
    return make(__file__,[],'P4466 九个 B34 下投影列能否局部寻址，精确系数反例',
       '在 23 对稳定同色事实中，九列方向能把最大保护写入压到最弱目标的十分之一。','保护键的线性组合给定任意列更新的必要下界。',
       RULE,'witness','Final product 17408 restricted to prespecified support, exact pre-round real matrix result.',dict(units=NINE))
def fractions(a):return [F(float(x)) for x in a]
def resolve(rows,target):
    # One equation per coordinate, one unknown per nonzero guard coefficient.
    n=len(rows)
    if n==0:return None
    A=[fractions(v)+[F(float(y))] for v,y in zip(rows.T,target,strict=True)]
    for j in range(n):
        piv=next((i for i in range(j,len(A)) if A[i][j]),None)
        if piv is None:return None
        A[piv],A[j]=A[j],A[piv]
        w=A[j][j]
        A[j]=[x/w for x in A[j]]
        for i in range(len(A)):
            if i==j:continue
            mult=A[i][j]
            A[i]=[u-mult*v for u,v in zip(A[i],A[j],strict=True)]
    if any(a[-1] for a in A[n:]):return None
    return [a[-1] for a in A[:n]]
def witness(z,ix):
    if len(ix)==0:return None
    x=z[0];P=z[1:]
    if not x.any():return dict(zero=True,rows=[],coeff=[])
    if len(x)==1:chosen=np.array([int(np.argmax(abs(P[:,0])))])
    else:
        norm=np.max(np.abs(P),axis=0)
        if (norm==0).any():return None
        Z=P/norm
        res=linprog(np.ones(len(ix)*2),A_eq=np.column_stack((Z.T,-Z.T)),b_eq=x/norm,
                    method='highs-ds',options={'primal_feasibility_tolerance':1e-9})
        if not res.success:return None
        chosen=np.flatnonzero(res.x[:len(ix)]!=res.x[len(ix):])
    v=resolve(P[chosen],x)
    if v is None:return None
    return dict(zero=False,rows=ix[chosen].tolist(),coeff=[str(y) for y in v])
def pools(q,s):
    guard=np.array([i for i in s['guards'] if q['cases'][i]['form']==0])
    need(len(guard)==384,'training')
    nonend=np.load(k.D/'prefix_map.npy')[guard]
    # Negative IDs -1-id encode prefix keys, positive or zero denote original rows.
    return guard,-1-np.unique(nonend[nonend>=0])
def compute(q,s):
    z=f64(u.source('B34','product')[:,NINE])
    other=f64(k.prefix()[:,NINE])
    g,pre=pools(q,s)
    results=[]
    for k1 in ['unit','nine']:
        for group in ['training','same_field','prefix']:
            for idx in s['endpoints']:
                ids=g if group=='training' else (g[g%2==idx%2] if group=='same_field' else pre)
                P=other[-1-ids] if group=='prefix' else z[ids]
                x=np.vstack([z[idx],P])
                w=witness(x[:,-1:] if k1=='unit' else x,ids)
                results.append(dict(support=k1,group=group,index=idx,proof=w))
    save(D/'witness.json',results)
def score(q,s,first):
    data=read(D/'witness.json')
    z=f64(u.source('B34','product')[:,NINE]);other=f64(k.prefix()[:,NINE])
    g,pre=pools(q,s)
    table=[];summary=[]
    for row in data:
        idx=row['index'];tag=row['group'];mode=row['support']
        x=q['cases'][idx];w=row['proof']
        lower=None;reject=False;count=0;coeffsum=None
        if w is not None:
            ids=np.array(w['rows'],dtype=int)
            count=len(ids)
            vals=[F(x) for x in w['coeff']]
            need(set(ids)<=set(pre if tag=='prefix' else g),'admission')
            if tag=='same_field':need(all(ids%2==idx%2),'field')
            P=other[-1-ids] if tag=='prefix' else z[ids]
            for k1 in ([-1] if mode=='unit' else list(range(9))):
                need(sum(a*b for a,b in zip(vals,fractions(P[:,k1]),strict=True))==F(float(z[idx,k1])),'identity')
            norm=sum(map(abs,vals),F(0))
            if norm:lower=float(1/norm)
            coeffsum=str(norm);reject=norm<10
        table.append(dict(case_id=mode+'_'+tag+'_'+x['case_id'],symbol=x['symbol'],field=x['field'],noun=x['noun'],
                   index=idx,group=tag,support=mode,count=count,certified=w is not None,l1=coeffsum,
                   bound=lower,reject=reject))
    for mode in ['unit','nine']:
        for tag in ['training','same_field','prefix']:
            rows=[v for v in table if v['support']==mode and v['group']==tag]
            need([v['index'] for v in rows]==s['endpoints'],'panel')
            vals=[v['bound'] for v in rows if v['bound'] is not None]
            a=np.array([v['reject'] for v in rows]).reshape(-1,2)
            summary.append(dict(support=mode,group=tag,certified=sum(v['certified'] for v in rows),
                 rejected=int(a.sum()),pair_impossible=int(a.any(1).sum()),both_impossible=int(a.all(1).sum()),
                 minimum=min(vals,default=None),median=float(np.median(vals)) if vals else None,maximum=max(vals,default=None)))
    return dict(groups=summary,primary=summary[3]),table,summary
if __name__=='__main__':execute(src.arguments(),ROOT,design,compute,score)
