"""Paired loss comparisons. Hctrl is the replay reference from the first experiment."""
from p4552_base import *
from p4552_measure import harmonize,readout
from p4552_heads import KEYS,ARMS
def run(d,store):
    items=bench()['items'];sets=list(groups(items));n=len(items)
    z=np.load(D/'heads/local/field.npz');pre=np.load(D/'native/local/field.npz')
    keys=KEYS+['Hctrl']
    def array(col):
        a=z[col];origin=pre[col]
        require(np.array_equal(origin[:,[0,1,ARMS.index('H')]],a[:,:3]),'repeat')
        return np.concatenate((a,origin[:,[ARMS.index('Hctrl')]]),1)
    rows,counts,pairs,raw=readout(keys,sets,items,array('score'),array('fp'),array('qk'))
    checks=[]
    for mode,x in [('color',raw['color']),('fp',raw['fp']),('D',raw['D'][...,0:1]),('ref',raw['D'][...,1:2])]:
        error=sq(x-x[:,:,:1])
        for tag,m,agg in sets:
            for r in range(2):
                e=error[m,r]
                for a,b in [('H','otherV'),('H','meanV'),('H','flat'),('only','refOnly'),('refOff','off'),('H','only'),('only','off'),('flat','otherV')]:
                    u=e[:,keys.index(b)]-e[:,keys.index(a)]
                    checks.append(add(dict(**tag,read=mode,reg=r,a=a,b=b),agg,dict(win=score49(u)),dict(gap=(u,e[:,1]))))
    trace=z['validation'].reshape(4,n,6)
    data=[]
    for l,x in enumerate(trace):
        data.append(dict(block=l,maxAbs=float(x[:,0].max()),maxMass=float(x[:,1].max()),rel=float(x[:,4].sum()/x[:,5].sum()),
            otherEnergy=float(x[:,2].sum()/x[:,5].sum()),flatEnergy=float(x[:,3].sum()/x[:,5].sum())))
    for name,table in [('effect',harmonize(rows)),('counts',counts),('pairs',pairs),('contrast',checks),('numeric',data)]:
        check41(d,name+'.csv',table,store)
    pack(d,'effects.npz',raw,store)
    print('fixed',data)
if __name__=='__main__':
    spec=dict(SPEC,analysis='Replay Hctrl via previously computed reference. Contrast loss paired across arms. Reference selected H based on native contributions. Compare perturbation scales separately. Off means close early cue edges only for selected heads under local dynamics.')
    calc(protocol('routes',spec,['native','measure','heads','routes'],['native','measure','heads']),run)
