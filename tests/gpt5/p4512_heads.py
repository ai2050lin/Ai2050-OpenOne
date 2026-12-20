"""Discovery on card only, leave one family out. No use of downstream scores."""
from p4512_effects import *
HT12=BASE12/'heads'
spec='Post-field stage. Rank 40 heads at B25 and B26 by projection of each native O write on total O change, on other-family cards. Compare raw head energy and preselected G36. Test 1/2/5 vs rest, H32, and BF16 replay residual on held families in each frame. No semantics inferred. All old prompts. R >.5 and gain .10 with positive lower vs remainder both frames for a candidate. Native interventions needed separately.'
def select12(q,l,log):
    data=np.load(D12/f'b{l}.npz')
    H=f64(data['H'][:,:2]).astype('f')
    h=H[:,1]-H[:,0];wo=f64(data['Wo']).astype('f')
    y=h@wo.T
    num=(h*(y@wo)).reshape(N,40,128).sum(-1,dtype=float)
    mass=(h*h).reshape(N,40,128).sum(-1,dtype=float)
    den=norm(y.astype(float))
    need(np.max(abs(num.sum(1)/den-1.))<1e-4,'sum')
    rows=[];cases=[];mask={};f=fam(q)
    for label,s in [('out',num),('raw',mass)]:
        scores=s[:680].reshape(85,8,40).sum(1)
        sort=np.array([np.argsort(-scores[f!=t].sum(0),kind='stable') for t in f])
        for n in [1,2,5]:
            name=label+str(n)
            mask[name]=np.tile((np.argsort(sort)<n).repeat(8,axis=0),(2,1))
    mask['H32']=np.tile(np.arange(40)==32,(N,1))
    mask['G36']=np.tile(np.isin(np.arange(40)//5,[3,6]),(N,1))
    for j,frame in enumerate(FRAMES):
        sl=slice(j*680,(j+1)*680)
        for a in range(40):
            cases.append(dict(case=str(l)+'_'+frame+'_'+str(a),head=a,layer=l,frame=frame,
                share=num[sl,a].sum()/den[sl].sum(),raw=mass[sl,a].sum()/mass[sl].sum(),
                **{k:int(u[0:680:8,a].sum()) for k,u in mask.items()}))
    x=f64(data['X']).astype('f')
    delta=x[:,1]-x[:,0]
    metrics={'roundResidual':float(score0(delta,y)),'panels':{}}
    for i,(k,u) in enumerate(mask.items()):
        pred=np.zeros_like(y)
        for a in np.where(u.any(0))[0]:
            s=slice(a*128,(a+1)*128);pred+=(h[:,s]@wo[:,s].T)*u[:,a:a+1]
        for j,frame in enumerate(FRAMES):
            def block(z):return z.reshape(2,85,-1)[j].astype(float)
            v=trial12(draw12(q),block(y),block(pred),block(y-pred));metrics['panels'][frame+k]=v
            rows.append(simple12(frame,l,k,v))
        log(str(l)+' '+k,8*(l-25)+i+1,16)
    metrics['selected']={k:[np.flatnonzero(r).tolist() for r in u[:680:8]] for k,u in mask.items()}
    return metrics,cases,rows
def calc_heads(q,log):
    res={};cases=[];rows=[]
    for l in [25,26]:
        res[str(l)],a,c=select12(q,l,log);cases.extend(a);rows.extend(c)
    return res,cases,rows
if __name__=='__main__':stage12(HT12,calc_heads,spec)
