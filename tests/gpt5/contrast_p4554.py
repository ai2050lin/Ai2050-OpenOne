"""P4554 post-manifest contrast and common-mode audit. Frozen exposures, same scores, no new GPU."""
from p4554_base import *
from p4554_routes import ARMS
from p4554_dose import sets54
MAN='0b5a94fedbbfc4733ef3b2c9ee5b933f2668b935223ab60b64bb50e8df95a0d0'
def run(d,store):
    sel,items,_=cases54()
    z=load54('routes');n=len(sel)
    x=z['score'][...,:11].astype(float).reshape(n,2,2,2,len(ARMS),11)
    top=classify(x)
    y=center(x);change=y-y[:,:,:,:,:1]
    common=change.mean(3);ind=(change[:,:,:,0]-change[:,:,:,1])/2
    a=sq(common).mean(2);b=sq(ind).mean(2)
    require(np.allclose(a+b,sq(change).mean((2,3))),'orthogonal partition')
    swapped=y[:,:,:,::-1,:1]
    baseline=sq(y[:,:,:,:,:1]-swapped).mean((2,3))[...,0]
    reverse=sq(y-swapped).mean((2,3))
    signal=(y[:,:,:,0]-y[:,:,:,1]).mean(2)
    opposite=dot(signal,signal[:,:,:1])<-1.e-10
    base=top[...,0];good=(base[:,:,:,0]!=base[:,:,:,1])&(base>=0).all(3)
    hits=(top==base[:,:,:,::-1,None]).all(3)&good[:,:,:,None]
    keep=(top==base[...,None]).all(3)&good[:,:,:,None]
    table=[];perm=[]
    for tag,m,agg in sets54(items):
        for j,arm in enumerate(ARMS):
            if arm=='F':continue
            for r in [0,1]:
                k=a[m,r,j];h=b[m,r,j];e=baseline[m,r]
                labels=dict(**tag,reg=r,arm=arm,eligible=int(good[m,r].sum()),bothSwap=int(hits[m,r,:,j].sum()),bothKeep=int(keep[m,r,:,j].sum()),
                    eligiblePairs=int(good[m].all((1,2)).sum()),bothAlways=int(hits[m,:,:,j].all((1,2)).sum()))
                table.append(add(labels,agg,dict(reverse=opposite[m,r,j],neither=(~opposite[m,r,j]&~(dot(signal[m,r,j],signal[m,r,0])>1.e-10))),
                    dict(common=(k,k+h),relative=((e-reverse[m,r,j]),e),size=(k+h,e))))
            # Check the natural minimum pairing. Does the other target provide a closer 11-vector than the original?
            own=a[m,:,j]+b[m,:,j]
            swap=reverse[m,:,j]
            require(np.allclose(own,sq(y[m,:,:,:,j]-y[m,:,:,:,0]).mean((2,3))),'error')
            wins=own>swap
            perm.append(summary49(dict(**tag,arm=arm,bothRaw=int(wins.all(1).sum())),agg,dict(closerOther=wins.mean(1),both=wins.all(1))))
    check41(d,'contrast.csv',table,store);check41(d,'match.csv',perm,store)
if __name__=='__main__':
    require(sha(D/'final.json')==MAN,'initial results')
    p=protocol('contrast',dict(SPEC,posthoc='Separate within-order target-common and target-contrast contributions to squared perturbation. Count exact reversals in both target questions only where natural top colors differ without ties. Keep both orders and both list aliases separate. Test if perturbed responses are closer to the other target than own over all 11 scores, average over orders before threshold. Same-color protection and truth distinct. No selection of eligible cases for continuous tests.',local_audit=MAN),['routes','repair','dose'],['routes','paths'])
    p['code']['contrast_p4554.py']=sha(HERE/'contrast_p4554.py')
    calc(p,run)
