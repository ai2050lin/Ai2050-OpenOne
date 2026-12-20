"""Exact feasibility bound on uniform offsets. No threshold fitted or intervention."""
import p4524_base
from p4534_behavior import *
B34X=R34/'intervals'
def bounds34(q,log):
    m=panel28(M34);e=panel28(E34);v=panel28(A34);x=e['x'];L=x[...,0];R=x[...,1]
    # Add one scalar to c relative to d. Success iff lower < shift < upper.
    lower=-L;upper=-R
    percol=((upper-lower)>2*EPS34).all((1,2))
    pername=(upper.min(2)-lower.max(2)>2*EPS34).all(1)
    perorder=(upper.min(1)-lower.max(1)>2*EPS34).all(1)
    margin=upper.min((1,2))-lower.max((1,2))
    one=margin>2*EPS34
    valid=m['c']!=m['d']
    sameWinner=v['two']
    need((~sameWinner|one).all()and (~one|perorder&pername).all()and(~perorder|percol).all(),'nested')
    rows=[];cases=[];record=readcsv16(M34)
    top=e['top'];gold=m['gold'];i,j=m['pair'].T
    for scope in ['primary','all','strong','strict','shared','devClean']:
        mask=m['scope_'+scope]
        def cnt(f):return int((mask&f).sum())
        rows.append(dict(scope=scope,n=int(mask.sum()),perQuestion=cnt(percol),perName=cnt(pername),perOrder=cnt(perorder),
           oneOffset=cnt(one),noOffset=cnt(sameWinner),changedNameBreak=cnt(pername&~one),changedOrderBreak=cnt(percol&~pername),
           noOrder=cnt(~percol),uniformRescueUpper=cnt(one&~sameWinner),genera=len(set(m['gen'][i[mask&one]]))))
    for h in np.flatnonzero(m['scope_primary']):
        row=record[h]
        cases.append(dict(left=row['left'],right=row['right'],each=bool(percol[h]),perName=bool(pername[h]),
           one=bool(one[h]),current=bool(sameWinner[h]),feasibility=float(margin[h]),
           worstLeft=int(lower[h].argmax()),worstRight=int(upper[h].argmin())))
    log('intervals',len(cases),len(cases))
    archive20(B34X,margin=margin,percol=percol,pername=pername,perorder=perorder,one=one)
    return dict(limit='Hypothetical scalar added to one color contrast shared by the two plants. Even oneOffset grants separate offsets for different pairs after observing labels. Not a common deployable setting or an edit. Ignores other colors. perQuestion is strict at 2e-7 vs 1e-7 for D.'),cases,rows
if __name__=='__main__':
    stage34(B34X,bounds34,'Post hoc, upper bound on correcting only a common color preference for BOTH species in the same preassigned contrast. Common all four vs role only vs question order only vs separate four. No fitting at all.',[M34,E34,A34],['p4534_behavior.py','p4534_prediction.py','p4534_features.py'])
