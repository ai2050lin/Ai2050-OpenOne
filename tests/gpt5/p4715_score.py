"""Predeclared vector contrasts on test pairs; each group contains both orders and four donors."""
from p4715_behavior import *
from p4715_predict import components,methods,tasks
def cen(x):
    z=x.astype(float)
    return z-z.mean(-1,keepdims=True)
def sums(a):
    u=a.reshape(len(a),-1)
    return boot(len(a))@np.sum(u*u,axis=1)
def var(a):
    u=a.reshape(len(a),-1)
    w=boot(len(a));m=u@u.T
    return w@m.diagonal()-((w@m)*w).sum(1)/len(a)
def ratios(a,b):
    e=var(a);p=var(b);u=var(a-b)
    return dict(R=ci(1-u/e),cos=ci((p+e-u)/(2*np.sqrt(p*e))),relative=ci(np.sqrt(p/e)))
def forecast15(y,train,f):
    scores={};actual=components(y['grid']);tr=components(train['grid'])
    for k in tasks:
        a=actual[k];b=f[k]
        st=var(a);R0=1-sums(b[0]-a)/sums(a-f[k+'Mean'])
        out={'sst':float(st[0]),'individual':ci(st/sums(a))}
        attempts=[]
        for j,name in enumerate(methods):
            r=ratios(a,b[j]);r['vsTrainMean']=ci(1-sums(b[j]-a)/sums(a-f[k+'Mean']))
            r['sse']=float(var(a-b[j])[0])
            attempts.append(1-var(a-b[j])/st)
            out[name]=r
        nearest=np.stack([tr[k][f['e0'][0,h,:,N:].argmax(0),h]for h in range(2)],1)
        out['nearest']=ratios(a,nearest)
        out['adv']={x:ci(attempts[3]-attempts[j])for j,x in enumerate(methods[:3])}
        out['passed']=bool(min(out['h14']['R'][1],out['adv']['names'][1],out['adv']['e0'][1])>0)
        scores[k]=out
    scores['joint']=all(scores[k]['passed']for k in tasks[:3])
    return scores
def rescue15(y):
    base=cen(y['mid'])[:,:,None,None]
    target=cen(y['self'])[:,:,None]-base
    native=cen(y['native'])[:,:,None]-base
    altmid=cen(y['freeMid'])[:,:,None]
    altt=cen(y['freeSelf'])[:,:,None]-altmid
    arms={'donor':cen(y['grid'][:,:,:,[1,3],:])-base,
          'wrong':cen(y['wrong'])-base,'noise':cen(y['noise'])-base,'fixedQ':cen(y['fixQ'])-base,'freeQ':cen(y['free'])-altmid}
    arms['negative']=arms['donor'][:,:,:,::-1]
    def R(z,x,metric=sums):
        return 1-metric(z-x)/metric(np.broadcast_to(x,z.shape))
    out={}
    for k,x in arms.items():
        t=altt if k=='freeQ' else target
        out[k]=dict(raw=ci(R(x,t)),within=ci(R(x,t,var)),native=ci(R(x,native)),
                    minus=ci(R(x[:,:,:,0],t[:,:,:,0])),plus=ci(R(x[:,:,:,1],t[:,:,:,1])),
                    perDonor=[ci(R(x[:,:,j],t[:,:,0]))for j in range(4)])
    out['selfVsNatural']=ci(R(target,native))
    out['relativeSize']=ci(np.sqrt(sums(target)/sums(native)))
    direct=R(arms['donor'],target)
    out['advantage']={k:ci(direct-R(arms[k],target))for k in ['wrong','noise','fixedQ','negative']}
    out['passed']=bool(out['donor']['raw'][1]>0 and out['advantage']['noise'][1]>0)
    out['semanticControl']=bool(out['advantage']['wrong'][1]>0)
    out['Qfeedback']=ci(R(arms['freeQ'],target)-R(arms['fixedQ'],target))
    out['donorSSE']=float(sums(arms['donor']-target)[0])
    out['baseEnergy']=float(4*sums(target)[0])
    return out
def decompose(x):
    # Separate object order, then jointly average recipient and donor.
    allmean=x.mean((0,2),keepdims=True)
    recv=x.mean(2,keepdims=True)-allmean
    don=x.mean(0,keepdims=True)-allmean
    joint=x-recv-don-allmean
    z=[float((np.broadcast_to(v,x.shape)**2).sum()/(x*x).sum())for v in (allmean,recv,don,joint)]
    assert abs(sum(z)-1)<1.e-8
    odd=.5*(x[:,0]-x[:,1])
    return dict(zip(['constant','receiver','donor','joint'],z),odd=ci(2*sums(odd)/sums(x)),
        receiverAfterCenter=ci(var(x.mean(2,keepdims=True).repeat(4,axis=2))/var(x)))
def sources(y,dim):
    mat=y['offsets'].astype(float);v=mat.shape[-1]
    h=(v-dim)//2
    assert 2*h+dim==v
    out={}
    for k,x in zip(('K','V','Q'),np.split(mat,[h,2*h],-1)):
        lens=np.linalg.norm(x,axis=-1)
        a=x/lens[:,:,None]
        m=a@a.transpose(0,2,1)
        r,c=np.triu_indices(4,1)
        out[k]=dict(perLayer=m[:,r,c].mean(1).tolist(),mean=float(m[:,r,c].mean()),min=float(m[:,r,c].min()),length=lens.tolist())
    return out
def signs15(y,b):
    z=cen(y['grid']);pref=np.array(b['pref'])[:,:,0]
    tgt=np.stack([pref,pref[:,::-1]],1)
    def project(x):
        p=tgt[:,:,0,None,None];q=tgt[:,:,1,None,None]
        return (np.take_along_axis(x,p,axis=-1)-np.take_along_axis(x,q,axis=-1))[...,0]
    g=z[:,:,:,3]-z[:,:,:,1]
    edits={'donor':g,'wrong':np.diff(cen(y['wrong']),axis=3).squeeze(3),
           'natural':np.diff(cen(y['native']),axis=2),'self':np.diff(cen(y['self']),axis=2),
           'freeQ':np.diff(cen(y['free']),axis=3).squeeze(3)}
    out={}
    for key,ix in b['masks'].items():
        if not ix:continue
        if key=='same':
            valid=(z.argmax(-1)==pref[:,0,None,None,None])[ix]
            mid=valid[:,:,:,2];a=valid[:,:,:,[1,3]]
            out[key]=dict(n=len(ix),midOK=int(mid.sum()//4),uniqueMid=len(ix)*2,
                eligible=int(mid.sum()*2),lost=int((mid[:,:,:,None]&~a).sum()),
                unchanged=int((mid[:,:,:,None]&a).sum()))
        else:
            out[key]=dict(n=len(ix),effect={k:mean(project(v)[ix])for k,v in edits.items()},
                positive={k:mean(project(v)[ix]>0)for k,v in edits.items()})
            if len(ix)>=2:
                out[key]['gainOverWrong']=mean(project(g-edits['wrong'])[ix])
    return out
def score15(tag):
    folder=verify15('cross',tag);b=read(R/(tag+'_behavior.json'))['test']
    y,t,f=[dict(np.load(folder/(k+'.npz')))for k in ('test','train','forecast')]
    a=components(y['grid']);s=cen(y['grid'])
    full=(s[:,:,:,4]-s[:,:,:,0])*.5
    curve=s[:,:,:,4]+s[:,:,:,0]-2*s[:,:,:,2]
    cs={'slope':ci(1-sums(full-a['slope'])/sums(full)),'curve':ci(1-sums(curve-a['curvature'])/sums(curve)),
        
        'bend':ci(.5*np.sqrt(sums(a['curvature'])/sums(a['slope'])))}
    p=forecast15(y,t,f);r=rescue15(y)
    out=dict(prediction=p,rescue=r,signs=signs15(y,b),structure={k:decompose(v)for k,v in a.items()},
        source=sources(y,describe(tag)['width']),dose=cs,
        semantic=bool(b['passed']and r['passed'] and r['semanticControl']))
    write(R/f'{tag}_score.json',out)
    print(tag,'rescue',[(k,round(r[k]['raw'][0],4))for k in ('donor','wrong','noise','fixedQ','freeQ')])
    print('predict',[(k,round(p[k]['h14']['R'][0],4))for k in tasks],p['joint'],out['semantic'])
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:score15(tag)
