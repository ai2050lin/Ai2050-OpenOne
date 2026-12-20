"""A fixed bank instead of the evaluation roster for subtracting name popularity."""
import p4524_base
from p4527_competition import *
B27=R27/'background'
def offset27(m,t,coef):
    # Training common names for science query bias; training scientific names for common bias.
    x,y=lex27(m,0),lex27(m,1);a,b=lex27(t,0),lex27(t,1)
    offsets=[]
    for k in LEX27:
        sx=kernel27(x[k],b[k]).mean(1);sy=kernel27(y[k],a[k]).mean(1)
        offsets.append(np.array([[sx,sy],[sx,sy]]))
    for k,l,p in SITES27:
        X=unit23(state27(m,l,p));mu=unit23(state27(t,l,p)).mean(0)
        offsets.append(np.array([[X[:,0,o]@mu[1,1-o],X[:,1,1-o]@mu[0,o]]for o in (0,1)]))
    return np.einsum('kt,tosn->kosn',coef,np.stack(offsets)),np.stack(offsets)
def background27(q,log):
    need(book(G27)['scopePass'],'scope')
    fresh=bundle27('fresh');train=bundle27('train');n=len(fresh['a'])
    old=np.load(O27/'local/panel.npz')
    methods=['chars','lexical','hidden','combined','answer34']
    coef=np.load(M27/'local/panel.npz')['coeff'][[METHODS27.index(t)for t in methods]]
    off,parts=offset27(fresh,train,coef);out=dict(offsets=off,components=parts);log('development bank',1,6)
    reports={};rows=[];cases=[]
    fam=[r['family']for r in fresh['a']]
    W=draw14(fam);W/=W.sum(1,keepdims=True)
    mask=fresh['masks']['same'];p=fresh['pairs'][mask];i,j=p.T
    for h,name in enumerate(methods):
        A=old[name+'_raw'];rows0=off[h,:,0];cols0=off[h,:,1]
        M=A-rows0[:,:,None]-cols0[:,None,:]
        diag=M.diagonal(axis1=1,axis2=2)
        D=diag[:,:,None]+diag[:,None,:]-M-M.transpose(0,2,1)
        need(abs(D.min(0)-old[name+'_margin']).max()<1e-10,'invariance')
        rank=np.stack([rank27(v)for v in M]);out[name+'_rank']=rank
        hi=(rank==1).all((0,2));raw=(old[name+'_raw_rank']==1).all((0,2))
        mid=np.max(rank,axis=(0,2));oldmid=old[name+'_raw_rank'].max((0,2))
        streng=(np.minimum(M[:,i,i],M[:,j,j])>np.maximum(M[:,i,j],M[:,j,i])+1e-7).all(0)
        r=dict(method=name,n=n,bothOrdersBothDirections=int(hi.sum()),lost=int((raw&~hi).sum()),added=int((~raw&hi).sum()),medianWorst=float(np.median(mid)),
               strictSame=int(streng.sum()),bothSame=int((hi[i]&hi[j]).sum()),one=int((rank==1).sum()))
        ci21(r,'rate',W@hi);ci21(r,'gain',W@(hi.astype(float)-raw))
        for model in ('chars','lexical'):
            if model+'_rank'in out:ci21(r,'vs'+model,W@(hi.astype(float)-(out[model+'_rank']==1).all((0,2))))
            else:
                for suffix in ('','Lo','Hi'):r['vs'+model+suffix]=None
        rows.append(r);reports[name]=r
        for ix,v in enumerate(fresh['a']):
            cases.append(dict(model=name,taxon=v['taxon'],alias=v['alias'],raw=int(oldmid[ix]),adjusted=int(mid[ix]),family=v['family'],
                              npForward=rank[0,ix,0],npReverse=rank[0,ix,1],pnForward=rank[1,ix,0],pnReverse=rank[1,ix,1]))
        log(name,h+2,6)
    archive20(B27,**out)
    return dict(report=reports,limit='Post hoc diagnostic. Same 155 old training species as fixed reference bank for every unknown plant. Offset computation needs no population of new query names. Still tested as retrieval against a supplied list of 895 candidates. No renormalization, extra threshold or claim of independent confirmation.'),cases,rows
if __name__=='__main__':
    stage27(B27,background27,'Post hoc transfer after observed mean correction. Use the uniform mean of ALL 155 P4526 development names in the corresponding opposite register and order, no recentering on the 895. Equal budgets and no new scoring fits. Check invariance of assignment differences and report strict same-color and unique global ranks separately.',[G27,O27,M27],['p4527_competition.py','p4527_identity.py','p4527_mechanism.py','p4527_capture.py'])
