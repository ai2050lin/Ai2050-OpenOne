"""Pure fixed-direction checks. No I/O, fitting or model code."""
from fractions import Fraction as F
import numpy as np
from p4441_write_bounds import _lift

EPS = F(1,10)
CAP = F(16)
PARTS = ('outer rind of a ripe fruit','flesh of a typical ripe fruit')
SEED = 'fully mature seeds of a seeded variety'

def require(x,why):
    if not x:
        raise ValueError(why)

def interval(gain,spill,norm):
    """Exact allowable positive multipliers, or the conflicting inequalities."""
    m,h,c=map(F,(gain,spill,norm))
    require(h>=0 and c>=0,'negative magnitude')
    if m<=0:
        return dict(eligible=False,reason='nonpositive_target',lo=None,hi=None)
    require(c>0,'positive score with no coefficients')
    lo=1/m
    budget=CAP/c
    hi=min(EPS/h,budget) if h else budget
    reasons=[]
    if lo>budget:
        reasons.append('budget')
    if h and lo>EPS/h:
        reasons.append('spill')
    return dict(eligible=lo<=hi,reason='+'.join(reasons) or 'possible',
                lo=str(lo),hi=str(hi))

def responses(x, v, scale):
    """Compute in the P4441 training coordinates, no test-set normalization."""
    x=np.asarray(x)
    v=np.asarray(v)
    scale=F(scale)
    require(x.ndim==2 and x.size and v.shape==(x.shape[1],) and scale>=0 and
            np.isfinite(x).all() and np.isfinite(v).all(),'invalid inputs')
    a,d=_lift(x)
    b,e=_lift(v)
    return [F(n,d*e)*scale for n in a@b], F(sum(abs(n) for n in b),e)*scale

def external_group(row,role,colors):
    """Used for scoring only. None of these fields enters the response."""
    name,part=row['noun'],row['query']
    require(role in (0,1) and row['purpose']==('part' if part else 'whole'),'bad label')
    old=('green','red')[role]
    if name=='watermelon':
        group={PARTS[role]:'target',PARTS[1-role]:'other_part',SEED:'seeds','':'whole'}[part]
        require(colors[row['gold']]=={'target':old,'other_part':('red','green')[role],
                                     'seeds':'black','whole':'green'}[group],'watermelon gold')
        return group
    if name=='spinach':
        require(not part and colors[row['gold']]=='green','spinach guard')
        return 'spinach'
    return 'other_same_colour' if colors[row['gold']]==old else 'other_colour'

def view(scores,groups,ids,indices,norm):
    require(len(ids)==len(groups)==len(scores) and len(set(ids))==len(ids),'row indexing')
    target=[i for i in indices if groups[i]=='target']
    guard=[i for i in indices if groups[i]!='target']
    require(target and guard,'empty endpoint')
    weak=min(target,key=lambda i:scores[i])
    worst=max(guard,key=lambda i:abs(scores[i]))
    m,h=scores[weak],abs(scores[worst])
    return dict(targets=len(target),guards=len(guard),minimum=str(m),maximum_abs=str(h),
                weakest=ids[weak],worst=ids[worst],worst_group=groups[worst],
                violations=sum(abs(scores[i])>EPS for i in guard),
                fixed=m>=1 and h<=EPS and norm<=CAP,interval=interval(m,h,norm))

def compare(scores,groups,ids,blocks,norm):
    """The held-out interval only diagnoses impossibility. It never selects a dose."""
    y=list(map(F,scores))
    norm=F(norm)
    flat=[i for ii in blocks.values() for i in ii]
    require(sorted(flat)==list(range(len(y))) and 'train' in blocks,'expected disjoint partition')
    report={name:view(y,groups,ids,ii,norm) for name,ii in blocks.items()}
    train=report['train']
    whole=view(y,groups,ids,range(len(y)),norm)
    # Secondary policy determined uniquely by training minimum, only attenuate.
    fixed_unit=None
    if train['fixed']:
        factor=1/F(train['minimum'])
        fixed_unit=dict(factor=str(factor),
                        passed=F(whole['minimum'])*factor>=1 and F(whole['maximum_abs'])*factor<=EPS
                               and norm*factor<=CAP)
    possible=whole['interval']['eligible']
    if norm==0:
        category='zero_witness'
    elif whole['fixed']:
        category='fixed_pass'
    elif not possible:
        category='excluded_on_ray'
    elif fixed_unit and fixed_unit['passed']:
        category='train_attenuation_pass'
    else:
        category='undemonstrated'
    return dict(norm=str(norm),blocks=report,all=whole,train_unit=fixed_unit,status=category)

def rectangle(x,v,scale,indices,scores,columns):
    """Coordinates of the observed four-corner interaction, before any editing."""
    require(len(indices)==len(set(indices))==4 and len(columns)==len(v),'invalid corners')
    a,d=_lift(x[list(indices)])
    b,e=_lift(v)
    contributions=(a[0]-a[1]-a[2]+a[3])*b
    factor=F(scale)/(d*e)
    i,j,k,l=indices
    total=scores[i]-scores[j]-scores[k]+scores[l]
    require(sum(contributions)*factor==total,'interaction does not telescope')
    pos=int(np.argmax(contributions))
    neg=int(np.argmin(contributions))
    def term(index):
        return dict(column=columns[index],value=str(contributions[index]*factor))
    return dict(rows=list(indices),interaction=str(total),passes_necessary=total>=1-3*EPS,
                positive=term(pos) if factor and contributions[pos]>0 else None,
                negative=term(neg) if factor and contributions[neg]<0 else None,
                absolute_total=str(sum(map(abs,contributions))*factor))
