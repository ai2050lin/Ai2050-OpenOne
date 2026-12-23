"""Test completely isolated q and k forecasts against interventions in list contexts."""
from p4553_base import *
from p4553_counter import mapping
from p4553_natural import LEVELS
from p4553_edge import KEYS
from p4553_signal import reads,sets53
def run(d,store):
    docs=read(D/'natural/local/inputs.json');sel=read(D/'edge/local/sample.json')
    items=[docs['test'][i]for i in sel];n=len(items)
    f=np.load(D/'counter/local/forecast.npz')
    require(np.array_equal(f['index'],mapping(docs,sel)[1]),'mapping')
    raw=f['odds'].astype(float).reshape(n,2,2,2,2,4,2,8).mean(-1)
    pred=signed(raw)
    vals=pred.mean(2)
    src=np.load(D/'edge/local/field.npz')['qk']
    actual=reads(src,n)[0][:,:,[KEYS.index(k)for k in ['F','cut','list','both']]]
    sim=np.load(D/'link/local/contrast.npz')['values'][sel]
    sets=[s for s in sets53(items)if s[0]['group']in ['all','changedSame','changedDiff','plain','cueLength','new']]
    rows=[];cases=[]
    work={'level':(actual,vals,pred),'change':(actual[:,1:2]-actual[:,:1],vals[:,1:2]-vals[:,:1],pred[:,1:2]-pred[:,:1]),
          'effect':(actual-actual[:,:,:1],vals-vals[:,:,:1],pred-pred[:,:,:,:1])}
    for task,(truth,both,alone)in work.items():
        for r,k in np.ndindex(truth.shape[1],4):
            if task=='effect' and k==0:continue
            for h in range(2):
                a=truth[:,r,k,h];b=both[:,r,k,h];err=(a-b)**2
                agree=score49(a*b);ctrl=score49(truth[:,r,k,1]*both[:,r,k,1])
                baseline=[score49(a*(sim[:,LEVELS.index(l),0,1]-sim[:,LEVELS.index(l),0,0]if task=='change'else sim[:,LEVELS.index(l),0,r]))for l in [0,12,20]]
                for tag,m,agg in sets:
                    v=dict(agree=agree[m],vsCtrl=(agree-ctrl)[m],positive=score49(a[m]),vsPositive=(agree-score49(a))[m],
                        first=score49(a[m]*alone[m,r,0,k,h]),second=score49(a[m]*alone[m,r,1,k,h]))
                    if k==0:
                        v.update({key:(agree-adv)[m]for key,adv in zip(['vs0','vs12','vs20'],baseline)})
                    loss=a[m]*a[m]
                    row=dict(**tag,task=task,reg=r,arm=['F','cut','list','both'][k],head=h)
                    rows.append(add(row,agg,v,dict(R=(loss-err[m],loss))))
    for i,j in enumerate(sel):
        for r in range(2):
            cases.append(dict(i=j,reg=r,names=items[i]['names'],trueD=actual[i,r,:,0].tolist(),predictD=vals[i,r,:,0].tolist()))
    from p4552_measure import harmonize
    check41(d,'scores.csv',harmonize(rows),store);check41(d,'examples.csv',cases,store)
    pack(d,'compare.npz',dict(pred=pred,actual=actual),store)
    print('comparisons',len(rows))
if __name__=='__main__':
    calc(protocol('score',dict(SPEC53,counter='Two isolated frames averaged, frozen RoPE QK sums vs true F and early target/list/both cuts for both earIy and matched control heads. level is D per list; change is historic minus current D (single row); effect is D_cut-D_F. R against zero. Cosine baselines only for F. Signed metrics tie half. Predictions of D not tests of truth. No parameter calibration.'),['signal','natural','edge','counter','score'],['natural','link','edge','counter']),run)
