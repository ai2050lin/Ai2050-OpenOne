from p4585_cross import *
from p4583_causal import grouped
def cross():
    root=verify85('cross1');out={}
    for num,tag in enumerate(['primary','transfer']):
        rr=np.load(EV/('transfermetric.npz' if num else 'metric.npz'))
        den=np.column_stack([rr['h'][:,0],rr['v'][:,:,0]])
        idx=rr['owner']//4
        family=np.array([z['family']for z in jsonread(PA)['plants'] if not z['train']])if num else fam
        sel=np.ones(len(family),bool) if num else keep
        ratio=grouped(family)
        def agg(x):
            v=np.zeros((len(family),3));np.add.at(v,idx,x);return v
        base=agg(den);meas=out[tag]={}
        values={}
        for mode in modes:
            z=np.stack([agg(np.load(root/f'{s}_{mode}_{num}.npy'))for s in seeds])
            values[mode]=z
            meas[mode]=dict(seed=(1-z[:,sel].sum(1)/base[sel].sum(0)).tolist())
        def report(x):
            return [ratio(x.mean(0)[:,k],base[:,k],sel)for k in range(3)]
        for k,r in values.items():meas[k]['mean']=report(base-r)
        a,c,e,g,h,i=values.values()
        for k,x in [('gain',a-g),('input',.5*(a-e+c-g)),('output',.5*(a-c+e-g)),('interaction',e-g-a+c),('rotation',g-h),('selfAdv',i-g)]:
            meas[k]=report(x)
        for key in ['SS','SE','ES','EE','RR','EEcross']:
            print(tag,key,np.round(np.array(meas[key]['seed'])*100,3).tolist())
        for key in ['gain','input','output','interaction','rotation','selfAdv']:
            print(tag,key,np.round([[u['value'],*u['ci']]for u in meas[key]],5).tolist())
    save(R85/'recurrence.json',out)
if __name__=='__main__':cross()
