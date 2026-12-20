"""Existing P4523 external selector bank, measured vs earlier frozen risk forecasts."""
import p4524_base
from p4529_base import *
def guard29(q,log):
    r,m=samples29();T=panel28(T29);F=panel28(W26)
    W=panel28(AUX23);bank=[v for v in ref15()if v['screen']]
    refs=[bank[k]for k in W['ids']]
    need(len(refs)==64 and not {v['code']for v in refs}&{v['code']for v in r},'non-target only')
    K=T['key'];A=T['level'];Y=np.abs(K*A[-1]).max(-1)
    old=panel28(U26);pos=m['who']-1323
    err=float(abs(Y[:,:,[0,2]].max(-1)-old['trueRisk'][:,pos]).max())
    need(err<1e-10,'replay')
    same=np.array([v['gold']for v in refs])[:,None]==m['gold'][None,:]
    related=np.array([[(u['genus'],u['family'])==(v['genus'],v['family'])for u in r]for v in refs])
    H=Y[:,:,1];C=Y[:,:,[0,2]].max(-1);V=H>.10
    forecasts=dict(knownNames=C)
    pan=dict(truth=Y,same=same,related=related)
    for l,c in [(27,4),(33,6)]:
        X=A[[5,12,20,27,30,33][:c]]
        reg=F['fit'+str(l)].reshape(64,2,2,c+1)
        # same input anticipated as the scientific register, never selecting best of both predictors
        beta=reg[:,[0,0,1]]
        predicted=(X.transpose(1,2,3,4,0)*beta[:,None,:,:,:c]).sum(-1)+beta[:,None,:,:,c]
        for label,B in [('direct',X[-1]),('ridge',predicted)]:
            pred=abs(B*K).max(-1)
            key=label+str(l)
            err=max(err,float(abs(pred[:,:,[0,2]].max(-1)-old[key][:,pos]).max()))
            forecasts[key]=pred[:,:,1]
        log('through'+str(l),c//2-1,4)
    need(err<1.e-10,'same forecast')
    stats=[];cases=[];gates={};counts={}
    sets=groups29(m)
    for pop,mask in sets.items():
        for label,pick in dict(all=np.ones_like(same),sameColor=same,different=~same,congeneric=related,sameGenusHue=related&same).items():
            select=pick&mask[None,:];t=select&V
            n=int(t.sum());cross=int((t&(C<=.10)).sum())
            who=t.any(0);info=report29(r,who)
            counts[pop+'_'+label]=[int(select.sum()),n,cross,info['species']]
            direct=int((t&(forecasts['direct33']>.1)).sum())
            for key,U in forecasts.items():
                pred=select&(U>.1);hit=int((pred&t).sum());alerts=int(pred.sum())
                row=dict(scope=pop,pool=label,method=key,eligible=int(select.sum()),true=n,newRisk=cross,alerts=alerts,hits=hit,
                    recall=hit/max(n,1),precision=hit/max(alerts,1),missMax=float(H[select&~pred].max(initial=0)),
                    eventSpecies=info['species'],eventGenera=info['genera'],eventFamilies=info['families'],eventSelectors=int(t.any(1).sum()))
                if key=='ridge33' and pop=='primary':
                    gates[label]=bool(n>=20 and info['genera']>=20 and info['families']>=10 and hit>=.9*n and hit>direct and alerts<=.05*select.sum())
                stats.append(row)
        log(pop,3,4)
    for i,j in zip(*np.where(V|(C>.10))):
        cases.append(dict(selector=refs[i]['taxon'],ref=inv.HUES[refs[i]['gold']],row=j,code=r[j]['code'],species=r[j]['taxon'],
           historical=r[j]['historical'],color=r[j]['color'],primary=j<164,same=same[i,j],sameGenus=related[i,j],
           current=Y[i,j,0],common=Y[i,j,2],historic=H[i,j],newRisk=V[i,j]and C[i,j]<=.1,
           **{k:u[i,j]for k,u in forecasts.items()}))
    pan.update(forecasts);archive20(W29,**pan);log('save',4,4)
    return dict(gates=gates,counts=counts,replay=err,limit='Counts [evaluated selector-name combinations, historical positives, historical only, distinct affected species]. No self, threshold >.1, max absolute score over both orders. KnownNames uses two other names both to hs34. Historical only forecast through 27 or 33. Error is measured for external products, not model editing damage.'),cases,stats
if __name__=='__main__':
    stage29(W29,guard29,SPEC29['prediction']+' Designate historical name as scientific for frozen ridge model, >0.10 max over NP,PN. Evaluate 64 non-target selectors, compare other-two names and direct current forecast. Same color restricted after scoring.',[T29,M29],['p4526_warning.py'])
