"""No selection on outcome. Paired estimates for precision sensitivity and causal controls."""
from p4566_analyze import *
def main():
    d=DIR/'precision/local';primary=DIR/'cuda1/local'
    for s in [d,primary]:
        idx=jsonread(s/'index.json')
        need(idx['state']=='completed','run')
        check(s/'field.npz',idx['files']['field.npz'])
    dest=DIR/'diagnostic';dest.mkdir()
    r=jsonread(DIR/'material.json')['rows']
    a=np.load(primary/'field.npz')
    b=np.load(d/'field.npz')
    i=b['ids'];Pwr=a['power'][i]
    dose=(Pwr[:,36]>0)&(np.max(abs(Pwr[:,26:29]/Pwr[:,36,None].clip(1e-12)-1),1)<=.03)
    donor=(Pwr[:,32]>0)&(np.max(abs(Pwr[:,33:36]/Pwr[:,32,None].clip(1e-12)-1),1)<=.03)
    labels=np.array([r[j]['obj']if j<2624 else r[j]['family'] for j in i])
    gold=np.array([r[j]['gold']for j in i])
    part=i<2624;tax=i%4<2
    match=np.array([r[j].get('eligible',False)for j in i])
    strict=np.array([r[j].get('strict',False)for j in i])
    groups=dict(parts=part,dosePart=part&dose,donorPart=part&donor,flower=~part,matched=match,taxon=match&tax,alternate=match&~tax,strict=strict,taxCommon=match&tax&donor,altCommon=match&~tax&donor)
    summary=[];names=jsonread(d.parent/'offline_plan.json')['design']['arms']
    for method,y in [('native',a['score'][i]),('tailFloat',b['score'])]:
        z=y.astype('f8')
        delta=z-z[:,:1];delta-=delta.mean(-1,keepdims=True)
        energy=sq(delta)
        wins=np.where((z==z.max(-1,keepdims=True)).sum(-1)==1,z.argmax(-1),-1)
        success=wins==gold[:,None]
        margin=np.take_along_axis(z,gold[:,None,None],-1)[...,0]-np.where(np.arange(11)==gold[:,None,None],-np.inf,z).max(-1)
        for group,keep in groups.items():
            def rec(metric,val,den=None):
                mu,lo,hi=estimate(labels[keep],val[keep],None if den is None else den[keep])
                summary.append(dict(method=method,group=group,metric=metric,n=int(keep.sum()),clusters=len(set(labels[keep])),avg=mu,lo=lo,hi=hi))
            rec('natural',success[:,0].astype(float))
            rec('jointContrast',energy[:,7]-energy[:,14])
            rec('jointMarginLoss',margin[:,0]-margin[:,7])
            rec('marginVsCtrl',margin[:,14]-margin[:,7])
            rec('nonadd',sq(delta[:,7]-delta[:,[1,2,4]].sum(1)),energy[:,7])
            rec('controlNonadd',sq(delta[:,14]-delta[:,[8,9,11]].sum(1)),energy[:,14])
            rec('threeWay',sq(delta[:,7]+delta[:,[1,2,4]].sum(1)-delta[:,[3,5,6]].sum(1)),energy[:,7])
            if method!='native' or np.all(dose[keep]):
                rec('doseVsActive',energy[:,26]-energy[:,27]);rec('doseVsRandom',energy[:,26]-energy[:,28])
                rec('doseVsActiveMargin',margin[:,27]-margin[:,26])
            if method!='native' or np.all(donor[keep]):
                rec('correctDonor',energy[:,7]-energy[:,23],energy[:,7])
                rec('wrongDonor',energy[:,7]-energy[:,24],energy[:,7])
                rec('donorAdvantage',energy[:,24]-energy[:,23],energy[:,7])
            for j in [1,2,4,7,8,9,11,14,15,16,17,18,19,20,21,22,29,31]:
                rec(names[j],energy[:,j])
                rec(names[j]+'_changes',(wins[:,j]!=wins[:,0]).astype(float))
                rec(names[j]+'_loss',margin[:,0]-margin[:,j])
            for j in (19,20,21):
                rec(names[j]+'_G',energy[:,7]-energy[:,j],energy[:,7])
    write(dest/'stats.csv',summary)
    save(dest/'index.json',dict(end=clock(),source=sha(d/'index.json'),native=sha(primary/'index.json'),script=sha(Path(__file__)),result=sha(dest/'stats.csv')))
    print('diagnostic',len(summary))
if __name__=='__main__':main()
