"""Post-hoc stress test. Fit a shape on OTHER lexical families' anchors, then swap the two endpoint sources."""
from p4709_score import *
grid=list(product(np.linspace(0,1,11),[.25,.5,.75],[1,2,4,8]))
def curve(points):
    pts=np.asarray(points)
    u=np.stack([np.tanh(s*(pts[:,0]*w+pts[:,1]*(1-w)-c))for w,c,s in grid])
    low=np.array([np.tanh(-s*c)for _,c,s in grid])
    high=np.array([np.tanh(s*(1-c))for _,c,s in grid])
    return (u-low[:,None])/(high-low)[:,None]
def transfer(tag):
    rows,A,pref,y,init,sur=load(tag);x=center(A['y']);y=center(y)
    J=curve(anchor);W=curve(hold)
    f=np.array([r['fam']for r in rows]);idx=np.arange(len(f))
    choices=np.load(R/tag[0]/'choice.npy')
    q=np.array(grid)[choices,0]
    wts={}
    for name,a in [('all',np.ones(len(q),bool))]+[(str(k),idx//2%4==k) for k in range(4)]:
        wts[name]=[int((q[a]<=.2).sum()),int((q[a]>=.8).sum()),int(a.sum())]
    # Recover saturated score from the selected shape by an independent least-squares fit.
    for k in np.unique(choices):
        ii=k==choices
        p=np.linalg.lstsq(np.stack([J[k],np.ones(9)],1),x[:,ii].reshape(9,-1),rcond=None)[0]
        calc=(np.stack([W[k],np.ones(len(hold))],1)@p).reshape(len(hold),-1,11)
        assert np.max(abs(calc-sur['saturated'][:,ii]))<1.e-8
    delta=x-x[0];d=delta[-1]
    fit=np.zeros((len(hold),384,1));types=np.zeros_like(fit)
    params={}
    for fam in range(6):
        params[str(fam)]=[]
        for k in range(5):
            train=f!=fam;test=f==fam
            if k<4:train&=(idx//2%4==k);test&=(idx//2%4==k)
            # Equal weights per row, squared loss over all colour contrasts.
            slope=(delta[:,train]*d[train]).sum((1,2))/(d[train]**2).sum()
            selected=int(((J-slope)**2).sum(-1).argmin())
            params[str(fam)].append([float(t)for t in grid[selected]])
            out=fit if k==4 else types
            out[:,test,0]=W[selected,:,None]
    m=center(init['full14'][:384])
    cross=x[0,idx^1]-x[0]
    pred=dict(shared=x[0]+fit*d,four=x[0]+types*d,natural=x[0]+fit*cross,
        blind=m+fit*(m[idx^1]-m),constant=sur['constant'],local=sur['local'],saturated=sur['saturated'])
    # Blind never sees own baseline, so score also relative to standing still with predicted baseline.
    def result(u):
        dct=forecast(y[u],{k:v[u]for k,v in pred.items()},x[0])
        dct['inputOnlyR']=1-float(((y[u]-pred['blind'][u])**2).sum()/((y[u]-m)**2).sum())
        dct['blind']['conditionalEventOnly']=True
        return dct
    interp=np.array([min(q)>=0 for q in hold])
    summary=dict(weights=wts,shapes=params,interp=result(interp),extra=result(~interp))
    write(R/f'{tag}_transfer.json',summary)
    print(tag,wts['all'],params['0'][-1])
    for k in ('interp','extra'):
        z=summary[k]
        print(k,[round(z[m]['R'],4)for m in ['saturated','shared','four','natural']],round(z['blind']['acc'],4),round(z['inputOnlyR'],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:transfer(tag)
