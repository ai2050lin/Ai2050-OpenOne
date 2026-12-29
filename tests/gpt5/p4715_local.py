"""Exploratory readouts by behavior eligibility. No refitting."""
from p4715_score import *
def local15(tag):
    f=verify15('cross',tag);Y=dict(np.load(f/'test.npz'));cal=dict(np.load(R/'cal'/tag[0]/'natural.npz'))
    b=read(R/f'{tag}_behavior.json')['test'];funnel=read(R/f'{tag}_funnel.json')
    single=np.array(b['pref'])
    ix=np.arange(N)[:,None]
    target=np.array([0,1,1,0,1,0,0,1])
    DIFF=(single[:,:,0]==single[:,:,1]).all(1)&(single[:,0,0]!=single[:,1,0])
    a=single[ix,target,0];bb=single[ix,1-target,0]
    D=(cal['controls'][N:,:,0].argmax(-1)==a).all(1)
    name=(cal['name'][N:,:,0].argmax(-1)==target).all(1)
    label=cal['label'][N:2*N].argmax(-1)
    cond=DIFF&D&name&((label==a).sum(1)>(label==bb).sum(1))
    assert int(cond.sum())==funnel['funnel']['letterOnlyGate']
    vals={}
    central=cen(Y['mid'])[:,:,None,None]
    selfY=cen(Y['self'])[:,:,None]-central
    D0=cen(Y['grid'][:,:,:,[1,3],:])-central
    D1=cen(Y['wrong'])-central
    N0=cen(Y['noise'])-central
    def R2(y,x):
        return ci(1-sums(y-x)/sums(np.broadcast_to(x,y.shape)))
    for key,test in [('qualified',np.isin(np.arange(N),b['masks']['qualified'])),('labelOK',cond),('stableDifferent',DIFF),('otherDiff',DIFF&~cond),('stableSame',(single[:,:,0]==single[:,:,1]).all(1)&~DIFF)]:
        if test.sum()<2:continue
        m={'n':int(test.sum()),'ids':(np.where(test)[0]+N).tolist()}
        for label,arr in [('donor',D0),('wrong',D1),('noise',N0)]:
            m[label]=R2(arr[test],selfY[test])
        if key!='stableSame':
            def project(arr):
                v=(arr[:,:,:,1]-arr[:,:,:,0])
                one=np.take_along_axis(v,single[:,:,0,None,None],axis=-1)
                two=np.take_along_axis(v,single[:,::-1,0,None,None],axis=-1)
                return (one-two)[test]
            delta=project(D0);ref=project(D1)
            m['positive']=mean(delta>0);m['signedAdv']=mean(delta-ref)
            m['selfMargin']=mean(project(selfY))
            m['ownColor']=mean(delta);m['wrongColor']=mean(ref)
        vals[key]=m
    # Cross-fit a competitor-independent baseline for individual sensitivity from donor average.
    # This uses actual interventions as diagnostics, never earlier predictions.
    g=components(Y['grid'])['slope']
    leave=(g.sum(2,keepdims=True)-g)/3
    vals['otherDonorsWithin']=ratios(g,leave)
    vals['swapOrderWithin']=ratios(g,g[:,::-1])
    vals['flipOrderWithin']=ratios(g,-g[:,::-1])
    vals['commonOffsetCorrection']=ratios(D0,D1)
    vals['wrongDifferenceEnergy']=ci(sums(D0-D1)/sums(D0))
    vals['meanStep']=mean(np.linalg.norm(g,axis=-1))
    vals['nativeStep']=mean(np.linalg.norm(cen(Y['natural'][:,:,0])-cen(Y['natural'][:,:,1]),axis=-1))
    write(R/f'{tag}_local.json',vals)
    print(tag,'label-specific',vals.get('labelOK',{}).get('signedAdv'),'different donor',vals['otherDonorsWithin']['R'])
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:local15(tag)
