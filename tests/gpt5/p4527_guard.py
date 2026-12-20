"""Earlier external-response predictors, applied without any new threshold or fit."""
import p4524_base
from p4527_mechanism import *
def guard27(q,log):
    need(book(G27)['scopePass'],'scope')
    m=bundle27('fresh');A=np.load(AUX23/'local/panel.npz');W=np.load(W26/'local/panel.npz')
    bank=[v for v in ref15()if v['screen']]
    old=[bank[i]for i in A['ids']];r=m['a']
    need(len(old)==64 and not {v['code']for v in old}&{v['code']for v in r},'non-targets')
    def proj(l,p,w):return np.einsum('sh,anoh->sano',A[w+'_W'],unit23(state27(m,l,p)),optimize=True)
    K=proj(12,0,'name12');X=[]
    for l in [5,12,20,27,30,33,34]:
        X.append(proj(l,3,'answer34'));log('hs'+str(l),len(X),8)
    X=np.stack(X);actual=abs(K*X[-1]);truth=actual.max((2,3));test=truth>.10
    split=actual.max(3)>.10;high=truth.argmax(1);idx=np.arange(64)
    need(((truth==truth[idx,high,None]).sum(1)==1).all(),'unique peak')
    panels=dict(truth=truth,actual=actual);rows=[];cases=[];gates={}
    for l,d in [(27,4),(33,6)]:
        fit=W['fit'+str(l)].reshape(64,2,2,d+1)
        H=np.einsum('snoj,jsano->sano',fit[:,:,:,:d],X[:d])+fit[:,None,:,:,d]
        for tag,Y in [('ridge',H),('direct',X[d-1])]:
            key=tag+str(l)
            forecast=abs(K*Y).max((2,3));panels[key]=forecast
            alarm=forecast>.10;hits=int((alarm&test).sum())
            rank=(forecast>=forecast[idx,high,None]).sum(1)
            prec=hits/max(int(alarm.sum()),1);rec=hits/max(int(test.sum()),1)
            top=int((rank<=10).sum())
            gates[key]=bool(min(prec,rec,top/64)>=.9)
            rows.append(dict(model=key,total=test.size,positive=int(test.sum()),alerts=int(alarm.sum()),hits=hits,
             precision=prec,recall=rec,top10=top,top1=int((rank==1).sum()),maxMiss=float(truth[~alarm].max()),
             mae=float(abs(truth-forecast).mean())))
            for i,j in enumerate(high):
                v=r[j];reg,order=np.unravel_index(actual[i,j].argmax(),(2,2))
                cases.append(dict(method=key,target=old[i]['taxon'],plant=v['taxon'],alias=v['alias'],via=v[['taxon','alias'][reg]],
                    order=['NP','PN'][order],actual=truth[i,j],forecast=forecast[i,j],rank=rank[i],
                    alert=alarm[i,j],labelsAbove=int(test[i].sum())))
    archive20(W27,**panels);log('risk',8,8)
    return dict(gates=gates,science=int(split[:,:,0].sum()),common=int(split[:,:,1].sum()),both=int(split.all(2).sum()),
        distinctSelectors=int(test.any(1).sum()),species=int(test.any(0).sum()),
        limit='Non-targets only. Four forms per taxon, maximize absolute response then count once. No actual edit.'),cases,rows
if __name__=='__main__':
    stage27(W27,guard27,DESIGN27['guard'],[N27,G27],['p4527_capture.py','p4527_mechanism.py','p4526_warning.py'])
