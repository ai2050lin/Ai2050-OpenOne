"""Post hoc diagnostics on locked predictions. No refitting."""
from p4693_score import *
def diagnostics(m):
    path,doc,z,p=load_data(m)
    i,j=np.array(doc['edges']).T
    y=center(z['base'])
    v=center(z['dynamic'])
    eps=v-y[j]
    a,b=np.where(~np.eye(4,dtype=bool))
    x=np.c_[np.eye(4)[a],np.eye(4)[b]]
    residual=np.eye(12)-x@np.linalg.pinv(x)
    def split(t):
        return (residual@t.reshape(-1,12,11)).reshape(-1,11)
    assert np.allclose(split(eps),split(v))
    stats={}
    for k,delta,pred in [('nonadditive',split(eps),split(p['epsilon'])),('additive',eps-split(eps),p['epsilon']-split(p['epsilon']))]:
        stats[k]=dict(benefit=ci(error(delta,0.)-error(delta,pred),i//8),
          real=ci(error(delta,0.),i//8),pred=ci(error(pred,0.),i//8),
          cosine=ci((unit(delta)*unit(pred)).sum(1),i//8))
    start,dest,end=win(y[i]),win(y[j]),win(v)
    third=(start!=dest)&(end!=start)&(end!=dest)
    k=np.arange(len(i))
    rank=(y[j]>y[j,end,None]).sum(1)+1
    margin=y[j,dest]-y[j,end]
    correction=eps[k,end]-eps[k,dest]
    assert (correction[third]>margin[third]).all()
    weak=gap(y[j])<=1
    for label,mask in [('weak',weak),('mid',(gap(y[j])>1)&(gap(y[j])<=3)),('high',gap(y[j])>3)]:
        t=third&mask
        stats[label]=dict(count=int(t.sum()),rank=np.bincount(rank[t],minlength=12).tolist(),
            predictedEnough=int(((p['epsilon'][k,end]-p['epsilon'][k,dest]>margin)&t).sum()),
            medianNeed=float(np.median(margin[t])),medianShift=float(np.median(correction[t])),
            trueRecipient=assessment(y[i],y[j],v,y[i],p['donor'],p['joint'],mask)['strict'],
            trueDonor=assessment(y[i],y[j],v,p['natural'][i],y[j],y[j]+p['epsilon'],mask)['strict'])
    stats['gapMAE']=float(abs(gap(p['natural'])-gap(y)).mean())
    for key,mask in [('win',third),('follow',end==dest)]:
        # Contrast only quartets represented in both bins, with at least one discordant pair in each.
        g=i//8
        rates=[]
        for h in [weak,gap(y[j])>3]:
            sub=h&(dest!=start)
            num=np.bincount(g[sub&mask],minlength=95)
            den=np.bincount(g[sub],minlength=95)
            rates.append(num/np.where(den==0,np.nan,den))
        diff=rates[0]-rates[1]
        stats[key+'MatchedQuartets']=[int(np.isfinite(diff).sum()),ci(diff[np.isfinite(diff)])]
    write(B/f'{m}_residual.json',stats)
    print(m,stats)
if __name__=='__main__':
    for m in models:diagnostics(m)
