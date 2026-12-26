"""Post-seal diagnostics, no refitting. Drop classes, compare observed and local loss."""
from p4659_metrics import *
def run(tag):
    items=read(B/'pairs.json')
    groups=np.array([a['group']for a in items])
    y=measured(tag,3)
    pred=np.load(B/(tag+'_forecast.npy'))
    results=[]
    for j in range(2):
        a,b,star=geometric(*local(y,'open')[::2])[j].T
        def loss(k):return energy(y['open_'+k][j]-y['open_native'][j])
        e=loss('erase')
        alpha=pred[4,j,:,2]
        vals={'quarter':e-loss('quarter'),'h8':e-loss('h8'),'adv':loss('quarter')-loss('h8'),
              'quadGap':abs(e*(1-2*a*alpha+b*alpha**2)-loss('h8')),
              'quarterGap':abs(e*(1-.5*a+b/16)-loss('quarter')),
              'quadAdv':e*(2*a*(alpha-.25)-b*(alpha**2-1/16)),
              'starVsFixed':e*((star-.25)**2*b+2*(star-.25)*(a-b*star)),
              'allocationRegret':e*((star-alpha)**2*b+2*(star-alpha)*(a-b*star)),
              'dose':e*alpha,'doseStar':e*star}
        subset={}
        for label,mask in subsets(items).items():
            cols={}
            names=np.unique(groups[mask])
            w=(groups[None,:]==names[:,None])&mask
            w=w/w.sum(1,keepdims=True)
            z=w@e
            for k,u in vals.items():
                r=w@u
                drop=(r.sum()-r)/(z.sum()-z)
                cols[k]=dict(mean=float(r.sum()/z.sum()),min=float(drop.min()),max=float(drop.max()),
                     minWhenOmit=names[drop.argmin()],maxWhenOmit=names[drop.argmax()],
                     positiveGroups=int((r>0).sum()),groupCount=len(names))
            subset[label]=cols
        results.append(subset)
        print(tag,j,[(k,*[round(r[z],4)for z in ['mean','min','max']],r['positiveGroups'])for k,r in subset['strict'].items()])
    write(B/(tag+'_stability.json'),results)
if __name__=='__main__':
    check_write(B,64<<20)
    for t in sys.argv[1:]or tags:run(t)
