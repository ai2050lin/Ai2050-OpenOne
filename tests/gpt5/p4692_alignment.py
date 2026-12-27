"""Secondary diagnostic using measured endpoints. Negative controls share the same subtracted recipient."""
from p4692_score import *
from p4691_predict import unit
def analyze_alignment(tag):
    rows=read(B/f'{tag}_new.json')
    z=np.load(verify(tag[0])/'arms.npz')
    donor=np.array([r['cycle'] for r in rows])
    wrong=donor[donor]
    idx=np.arange(len(rows))
    keep=(wrong!=idx)&(donor!=idx)
    x=center(z['base'][:len(rows)])
    swap=center(z['cycle_full'])
    a=unit(swap-x)
    actual=(a*unit(x[donor]-x)).sum(1)
    control=(a*unit(x[wrong]-x)).sum(1)
    def avg(v,mask=keep):return ci(v[mask],idx[mask]//2)
    out=dict(n=int(keep.sum()),correct=avg(actual),sham=avg(control),gain=avg(actual-control))
    rank=x[donor].argsort(1)
    winner=rank[:,-1]
    gap=x[donor][idx,winner]-x[donor][idx,rank[:,-2]]
    switched=(winner!=x.argmax(1))&(donor!=idx)
    for label,mask in [('small',gap<=1),('medium',(gap>1)&(gap<=3)),('large',gap>3)]:
        sel=mask&switched
        win=swap.argmax(1)
        out[label]=dict(n=int(sel.sum()),toDonor=int(((win==winner)&sel).sum()),
                third=int(((win!=winner)&(win!=x.argmax(1))&sel).sum()))
    print(tag,out)
    write(B/f'{tag}_alignment.json',out)
if __name__=='__main__':
    for tag in models:analyze_alignment(tag)
