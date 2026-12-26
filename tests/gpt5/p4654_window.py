"""Only the two off-diagonal questions are new to this phase."""
from p4654_audit import *
def compute(tag):
    q,idx,y,z,st,blocks=load(tag)
    pred=np.load(B/(tag+'_forecast.npz'))
    gold=np.array([v['gold'] for v in q['dirs']])
    y=y[idx];n=len(y);j=np.arange(n)
    eligible=(y.argmax(-1)==gold[:,None,None,None]).all((1,2,3))&st
    g=gap(y);cost=g.max(-1)
    sim=pred['sim']
    assert (cost[st]>0).all()
    nc=cost[:,:,:,[1,2]];ns=sim
    true=window(nc,ns)
    full=window(cost,np.repeat(sim,2,-1))
    def pair(ok):return int((ok&ok[j^1]).sum()//2)
    def possible(w):return w[:,0]<w[:,1]
    out={};rows=[]
    ci=lambda x:bootstrap(x,blocks)
    def window_summary(key,w):
        dose=w[:,2]
        hit=sim*dose[:,None,None,None]>nc
        allnew=hit[:,0].all((1,2))
        protect=~hit[:,1:].any((1,2,3))
        use=possible(w)&st
        ok=use&allnew&protect
        a,b=true[:,0],true[:,1]
        assert np.array_equal(ok,st&(dose>a)&(dose<b))
        joint=ok&(dose>full[:,0])&(dose<full[:,1])
        both=np.isfinite(b)&np.isfinite(w[:,1])&st
        ratio=abs(np.log(b[both]/w[both,1])) if both.any()and (w[both,1]>0).all()else []
        return dict(predict=int(use.sum()),false=int((use&~possible(true)).sum()),miss=int((~use&possible(true)&st).sum()),
            short=int((use&~allnew).sum()),leak=int((use&~protect).sum()),single=int(ok.sum()),pair=pair(ok),
            full=int(joint.sum()),fullPair=pair(joint),eligibleFull=int((joint&eligible).sum()),eligiblePairs=pair(joint&eligible),
            lowerMAE=float(abs(w[st,0]-a[st]).mean()),upperFinite=int(both.sum()),upperMedianLog=float(np.median(ratio))if len(ratio)else None)
    out['oracle']=dict(new=int((possible(true)&st).sum()),newPair=pair(possible(true)&st),full=int((possible(full)&st).sum()),fullPair=pair(possible(full)&st),
          eligible=int(eligible.sum()),eligiblePair=pair(eligible),eligibleFull=pair(possible(full)&eligible))
    for k in ['mean','form','h0','h8','prefix','tail','mix','constant']:
        w=pred[k+'_bounds'] if k!='constant' else np.tile([0,np.inf,read(O53/(tag+'_reader.json'))['self8']['level']],(n,1))
        stats=window_summary(k,w)
        if k!='constant':
            v=pred[k][idx]
            # evaluate each English item only once; three names per target, two combinations
            stats.update(costMAE=ci(abs(v[:,0,:,:,-1]-nc[:,0]).mean((1,2))),
                opponent=ci((v[:,0,:,:,:-1].argmax(-1)==g[:,0][:,:,[1,2]].argmax(-1)).mean((1,2))))
        out[k]=stats
        for i,d in enumerate(q['dirs']):
            values=w[i]
            rows.append(dict(direction=i,strict=int(st[i]),eligible=int(eligible[i]),name=q['items'][idx[i,0]]['names'][0],
                method=k,lo=values[0],hi=values[1],dose=values[2],newLow=true[i,0],newHigh=true[i,1],allLow=full[i,0],allHigh=full[i,1],
                passNew=int(true[i,0]<values[2]<true[i,1]),passAll=int(full[i,0]<values[2]<full[i,1])))
    write(B/(tag+'_interval.json'),out);dump(tag+'_interval.csv',rows)
    print(tag,out['oracle'])
    for k,v in list(out.items())[1:]:print(k,v.get('costMAE',[None])[0],*[v[a]for a in ['predict','false','short','leak','single','pair','full','fullPair','eligiblePairs']])
if __name__=='__main__':
    for t in tags:compute(t)
