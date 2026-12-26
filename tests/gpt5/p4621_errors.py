"""Exploratory, after the primary q7 assessment. Fixed top two versus multiple boundaries."""
from p4621_external import *
def auc(f,b):
    n=count(b);return float((rankdata(f.flatten())[b.flatten()].sum()-n*(n+1)/2)/(n*(b.size-n)))
def main():
    check_write(C,1<<23)
    a=np.load(C/'pred.npz');u=np.load(C/'external.npz')
    q=np.load(C/'edits.npz')['queries']
    p=ready('edit1')
    raw=np.load(p/'scores.npz')
    base=raw['b'][q];old=g[u['receiver']];tar=new[u['receiver']]
    margin=np.take_along_axis(base,old[...,None],axis=-1)[...,0]-np.take_along_axis(base,tar[...,None],axis=-1)[...,0]
    same=(new[test,None]==tar)&(q%12<4)
    h=u['changed'];risk=a['pred'][-1]+a['base'][None,:,None]
    report={}
    for i,k in enumerate(['dual','expanded']):
        r=risk[i];z=report[k]={}
        z['risk']={}
        methods={'gap':-np.broadcast_to(a['base'][:,None],r.shape),'one':-r,'both':np.maximum(-r,np.where(same[:,None],-margin[:,None]-a['alt'][i],-np.inf))}
        for mode,f in methods.items():
            flag=f>0;flower=np.broadcast_to((q%12<4)[:,None],flag.shape)
            z['risk'][mode]=dict(auc=auc(f,h[i]),flowerAUC=auc(f[flower],h[i][flower]),tp=count(flag&h[i]),fp=count(flag&~h[i]))
        z['fixedOverlaps']=count((u['anchor'][0]>=0)&(u['anchor'][0]+u['observed'][i]<0)&h[i])
        print(k,z)
    report['rateMatchedSubset']={}
    Lc=np.load(C/'local.npz')
    local=winners(Lc['scores'])
    both=np.all((local[[0,2]][:,:,:,[12,14]]==new[None,test,None,None]),axis=(0,3))
    report['rateMatchedSubset']=dict(n=count(both),baseline=count(h[0][both]),expanded=count(h[1][both]))
    print(report['rateMatchedSubset'])
    a=gain(Lc['scores'][1]-Lc['base'])
    raw=a[:,:,14]-a[:,:,15]
    t=raw.mean(1)/2;u=(raw[:,0]-raw[:,1])/4
    report['alias']=dict(symmetric=ci(t,test),asymmetric=ci(abs(u),test),both=count(t>abs(u)),rawMean=float(raw.mean()))
    print(report['alias'])
    write(C/'errors.json',report)
if __name__=='__main__':main()
