"""Additional one-intervention design based exclusively on old other-family scores."""
from p4617_mechanism import *
from p4617_metrics import *
def select():
    check_write(J,1<<22)
    y=np.load(Z/'late1/scores.npy').astype(float)
    v=center(y-y[:1]);d=diff(v)
    base=np.zeros_like(d);base[bits]=v[bits]
    low=[a+b for a,b in pairs]
    choices=[]
    for f in range(4):
        tr=(families[test]%4!=f)
        losses=[]
        for m in low:
            q=base.copy();q[m]=d[m]
            losses.append(float(summary(sq((v-expand(q))[[k for k in masks if k.bit_count()>=3]][:,tr]).mean((0,2)),test[tr])))
        choices.append(low[np.argmin(losses)])
    assert not (J/'extra.json').exists()
    write(J/'extra.json',dict(time=time.strftime('%F %T'),selection=choices,src=sha(Path(__file__))))
    print(choices)
def check():
    check_write(J,1<<23)
    y=np.load(data('route1')/'scores.npy').astype(float)
    z=np.load(J/'routePred.npz');v=center(y-y[:1]);d=diff(v)
    extra=read(J/'extra.json')
    assert extra['src']==sha(Path(__file__))
    high=[m for m in masks if m.bit_count()>=3]
    sel=np.array(extra['selection'])[families%4]
    est=z['add'].copy()
    for j in high:
        est[j]+=d[sel,np.arange(101)]*((sel&j)==sel)[:,None,None]
    truth=(y.argmax(-1)!=y[0].argmax(-1))&correct[:,4:]
    out={}
    for s,idx in strata17().items():
        val=out[s]={}
        for k,p in [('add',z['add']),('plus1',est),('quadratic',z['quadratic']),('measured2',z['measured2'])]:
            eh=sq((p-v)[high]).mean((0,2))
            delta=sq((z['add']-v)[high]).mean((0,2))-eh
            event=((y[0]+p).argmax(-1)!=y[0].argmax(-1))&correct[:,4:]
            f=event[high][:,idx];h=truth[high][:,idx]
            val[k]=dict(mse=summary(eh[idx],idx),gain=ci(delta[idx],idx),f1=float(2*(f&h).sum()/max(1,f.sum()+h.sum())))
        m=truth[15,idx]
        predicted=((y[0]+z['add']).argmax(-1)!=y[0].argmax(-1))&correct[:,4:]
        no_single=~truth[bits][:,idx].any(0)&m
        val.update(full=int(m.sum()),jointOnly=int(no_single.sum()),jointAdd=int((no_single&predicted[15,idx]).sum()))
    write(J/'economy.json',out);print(out['hold'])
if __name__=='__main__':
    import sys
    if sys.argv[1]=='select':select()
    else:check()
