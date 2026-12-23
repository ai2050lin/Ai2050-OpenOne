"""Time-window salience, functional correspondence and residual mistakes under matched name lengths."""
from p4554_base import *
from p4554_suffix import WINDOWS,select54
from p4554_rank import pockets
def run(d,store):
    keep,bank=select54();ab,_,sets=pockets()
    data=load54('isolated');arms=list(WINDOWS)
    require(np.array_equal(keep,data['keep']),'ids')
    y=data['score'][...,:11].astype(float).reshape(len(bank),3,2,len(arms),11)
    score=center(y)
    top=classify(y);gold=np.array([a['gold']for a in bank])
    correct=top==gold[:,None,None,None]
    delta=score[ab[:,0]]-score[ab[:,1]]
    contrast=delta.mean(2)
    diff=delta-delta[:,:,:,:1]
    loss=sq(diff).mean(2)
    ok=correct[ab].mean((1,3))
    tab=[];align=[];cards=[];behavior=[]
    for i,row in enumerate(bank):
        for k,name in enumerate(arms):
            cards.append(dict(code=row['code'],genus=row['genus'],name=row['names'],gold=row['gold'],arm=name,top=top[i,:,:,k].tolist(),all6=int(correct[i,:,:,k].all())))
    for j,name in enumerate(arms):
        for r in range(3):
            z=correct[:,r,:,j];natural=correct[:,r,:,0]
            behavior.append(dict(reg=r,arm=name,n=len(z),hits=int(z.sum()),lost=int((natural&~z).sum()),won=int((~natural&z).sum()),
                all6=int(correct[:,:,:,j].all((1,2)).sum()),changed=int((top[:,r,:,j]!=top[:,r,:,0]).sum())))
    for tag,m,agg in sets:
        for r in range(3):
            e=loss[m,r];den=e[:,1]
            for j,arm in enumerate(arms):
                a=contrast[m,r,j];f=contrast[m,r,0]
                align0=dot(unit(a),unit(f))
                tab.append(add(dict(**tag,reg=r,arm=arm),agg,dict(hit=ok[m,r,j],cos=align0),dict(G=(den-e[:,j],den),
                    vsLate=(e[:,5]-e[:,j],den),vsOutside=(e[:,7]-e[:,j],den),relative=(sq(a),sq(f)))))
        # Ask if the direction of the causal effect agrees between common and both scientific names.
        for kind,mat in [('response',contrast),('minusNever',contrast-contrast[:,:,1:2])]:
            for j,arm in enumerate(arms):
                if kind=='minusNever' and j==1:continue
                q=mat[m,2,j];a=mat[m,0,j];h=mat[m,1,j]
                a0=dot(unit(q),unit(a));a1=dot(unit(q),unit(h))
                align.append(summary49(dict(**tag,method=kind,arm=arm),agg,dict(cur=score49(a0),old=score49(a1),cosCur=a0,cosOld=a1,both=(a0>1.e-11)&(a1>1.e-11))))
    for k,v in [('window',tab),('align',align),('owners',cards),('behavior',behavior)]:check41(d,k+'.csv',v,store)
    pack(d,'signals.npz',dict(y=score,delta=delta,gold=gold,top=top),store)
if __name__=='__main__':
    calc(protocol('windows',dict(SPEC,analysis="Single-name F normalized squared error relative never, on congeneric centered A-B scores per question before averaging squared losses. Compare mid vs outside and early vs late by register. Measure concordance of two objects responses separately after averaging templates. Color alignment not identity evidence. Single-owner behavior raw counts."),['windows','suffix','rank','isolated'],['isolated']),run)
