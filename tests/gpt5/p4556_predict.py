"""Predict the more context-sensitive naming form before looking at outcomes. No regression."""
from p4556_identification import *
def run(d,store):
    doc=data();pairs=doc['pairs'];idx=np.array([v['ids']for v in pairs]);n=len(doc['subjects'])
    i,j=idx.T;h=np.array([v['pos'][6]-v['pos'][4]for v in doc['rows']]).reshape(n,2,2)[:,0]
    require((h[i]==h[j]).all(),'token baseline')
    raw={};rows=[]
    for scene,stage in [('old','internal'),('focus','focus')]:
        z=field(stage)
        s=center(z['score'][...,0,:11].astype(float))
        x=s[i]-s[j]
        Y=sq(x[:,1]-x[:,0])
        lookup=np.full((n,n),-1,int);lookup[tuple(z['edges'].T)]=np.arange(len(z['edges']))
        pred={'longer':h[i],'shorter':-h[i],'alwaysCommon':np.tile([1,0],(len(i),1)),'alwaysScientific':np.tile([0,1],(len(i),1))}
        def modulator(g):
            # Features are only within-prompt whole-name or terminal cosines before the answer.
            G=g.astype(float)
            diff=G[lookup[i,i]]+G[lookup[j,j]]-G[lookup[i,j]]-G[lookup[j,i]]
            def unitgap(A):return np.stack([A[:,r,r]+A[:,r+2,r+2]-2*A[:,r,r+2] for r in range(2)],1)
            return unitgap(diff),unitgap(G[lookup[i,i]])+unitgap(G[lookup[j,j]])
        for l in ([4,8,12,16,20,24,28,36] if scene=='old' else [16]):
            g=z['gram'+str(l)][0]
            F,power=modulator(g[0])
            pred['hs'+str(l)]=F
            if l==16:
                pred['sumPower']=power
                pred['terminal']=modulator(g[1])[0]
                pred['stem']=modulator(g[2])[0]
        if scene=='focus':
            gs=z['gap'].astype(float).sum(0).reshape(n,2,2,4).mean(1)
            for k,name in enumerate(['laterA','laterV','laterJoint','laterEnd']):pred[name]=gs[i,:,k]+gs[j,:,k]
            pred['oldOutcome']=raw['oldY']
        raw[scene+'Y']=Y
        def who(a):return score49(a[:,0]-a[:,1])
        def win(a):return .5+2*(who(Y)-.5)*(who(a)-.5)
        for name,q in pred.items():
            raw[scene+name]=q
            for tag,m,agg in sets(pairs):
                v=win(q)[m]
                rows.append(add(dict(**tag,context=scene,rule=name),agg,dict(accuracy=v,positive=who(q)[m],
                    vsCommon=v-win(pred['alwaysCommon'])[m],vsScientific=v-win(pred['alwaysScientific'])[m],vsLength=v-win(h[i])[m],
                    vsShort=v-win(-h[i])[m],vsSum=v-win(pred['sumPower'])[m]),{}))
    check41(d,'comparison.csv',rows,store)
    pack(d,'predictions.npz',raw,store)
if __name__=='__main__':
    spec=dict(SPEC,question="Which query form (common/scientific) has larger squared change of centered A-B hue contrast between the two frames? Both prompts known, outcome never in hs16 input. Hypothesis: larger context-dependent movement of the unit whole-name difference at hs16 wins. Pass only if interval gain above both constant forms and both token-length signs in both panels on matched focus prompts. Other hidden layers and forms, sum of squared individual name shifts, historical outcomes and downstream A/V write energies are diagnostics. No fitting; unrelated effects and split ties count half. Exposed exploratory follow-up.")
    calc(protocol('predict',spec,['predict','internal','identification'],['internal','focus']),run)
