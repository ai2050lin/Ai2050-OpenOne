"""Identity diagnostic on existing compressed readouts. Binary alias matching and white ablation in metrics."""
from p4555_base import *
from p4555_dose import STEPS
def run(d,store):
    z=field('dose');raw=z['score'][...,:11].astype(float)
    panel0=panel();i,n,_=panel0['idx'];a=2*n
    groups=[('list',panel0['recs'][i:i+n],slice(0,a),2),('solo',read(D/'balanced/local/input.json')['items'],slice(a,None),1)]
    metrics=[];links=[];reduced=[]
    for name,items,sl,r in groups:
        sim=z['sim'][sl].astype(float).reshape(-1,r,len(STEPS),2)
        require(np.max(np.abs(sim[:,:,0,0]-sim[:,:,0,1]))<1.e-5,'embedding context invariant')
        color=np.array([v['same'] for v in items])
        y=raw[sl].reshape(-1,r,2,2,2,8,11)
        for group0,m in [('all',np.ones_like(color)),('same',color),('diff',~color)]:
            cases0=[v for j,v in enumerate(items)if m[j]];g=group49(cases0)
            tag=dict(panel=name,group=group0,**meta49(cases0))
            v=sim[m];base=score49(v[:,:,0]).mean((1,2))
            for j,k in enumerate(STEPS):
                s=v[:,:,j];per=score49(s).mean((1,2))
                metrics.append(add(dict(**tag,hs=k,nAll=int((s>0).all((1,2)).sum())),g,
                    dict(cos=s.mean((1,2)),matched=per,gain=per-base,allPos=(s>0).all((1,2)),
                    allNeg=(s<0).all((1,2)),flip=((s[...,0]*s[...,1])<0).mean(1)),{}))
            # For each prefix, keep the within-register difference then compare natural output vs causal movement.
            for white in [True,False]:
                vals=y[m]if white else np.delete(y[m],9,-1)
                x=center(vals[:,:,:,:,0]-vals[:,:,:,:,1])
                F=x[...,0,:];out=score49(dot(F[:,:,:,0],F[:,:,:,1]))
                loss=sq(x.mean(2)-x.mean(2)[:,:,:,:1]);err=sq(x-x[:,:,:,:,:1])
                for k in [2,4,6]:
                    cut,good,bad=[loss[...,j] for j in [1,k,k+1]]
                    def avg(q):return q.mean((1,2))
                    reduced.append(add(dict(**tag,keepWhite=white,scale={2:.125,4:.25,6:1.}[k]),g,
                        dict(W=avg(score49(bad-good)),natural=avg(out)),dict(G=(avg(cut-good),avg(cut)),gap=(avg(bad-good),avg(cut)))))
                if name=='solo' and white:
                    h=score49(err[...,5]-err[...,4])[:,0]
                    for receiver in range(2):
                        target=h[:,1,receiver];ref=target.copy()
                        def acc(pred):return .5+(2*pred-1)*(target-.5)
                        for lbl,q in [('hs0',score49(v[:,0,0,0])),('hs12',score49(v[:,0,3,0])),
                                     ('hs20',score49(v[:,0,5,0])),('firstNatural',out[:,0,0]),('firstTransfer',h[:,0,receiver])]:
                            links.append(add(dict(**tag,receiver=receiver,predictor=lbl),g,
                                dict(hit=acc(q),gain=acc(q)-ref,always=ref),{}))
    for key,result in [('identity',metrics),('cross',links),('white',reduced)]:
        check41(d,key+'.csv',result,store)
if __name__=='__main__':
    spec=dict(SPEC,extra="Exploratory sensitivity. Normalized whole-name state pooled over tokens, same-form A-B across registers, sign tests binary assignment (not many-choice). Test both prefix/order signs, subtract embedding within pair. Compare first-prefix natural output and interventional win as stronger baselines for the same second-prefix outcome, separately label interventions. Also drop white from the loss and recenter, no change to real model or behavior. Report both panels, do not pool.")
    calc(protocol('locality',spec,['locality','dose','engine','survey'],['dose','calibrate']),run)
