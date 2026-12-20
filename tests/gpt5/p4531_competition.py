"""One cross-family transfer rule for each frozen representation. No query-label inputs."""
import p4524_base
from p4531_static import *
from scipy.special import expit,logsumexp
from scipy.optimize import minimize
CHOICE31={
 'spelling':['chars','tokens'],
 'embed':['span0'],
 'span':['span12','span20'],
 'one':['name12','last34'],
 'heads':['twoHeads'],
 'shifted':['shiftHeads'],
 'pre':['pre33'],'gate':['gate33'],'up':['up33'],'product':['z33'],'early':['z20'],
 'pair':['gate33','up33'],
 'late':['gate33','up33','z33'],
 'condition':['span12','span20','twoHeads','z33'],
 'noProduct':['span12','span20','twoHeads','up33'],
 'hybrid':['chars','tokens','span12','span20','twoHeads','z33']}
def basis31(x):
    # fixed expansion: best order in each of two names, better anchor, and agreement
    a,b=x.transpose(1,0,2)
    return [a,b,np.maximum(a,b),a*b]
def matrix31(methods,X,ii,jj):
    return np.stack([v.ravel() for k in methods for v in basis31(X[k][ii][:,:,jj])],1).astype(float)
def fit31(D,y):
    loc=D.mean(0);scale=np.maximum(.01,D.std(0))
    X=(D-loc)/scale
    # Exact Bernoulli total loss, no prevalence adjustment. Shared coefficients only.
    def run(b):
        t=X@b[1:]+b[0];a=expit(t)-y
        return (np.logaddexp(0.,t).sum()-t@y+0.5*(b[1:]@b[1:]),np.r_[a.sum(),X.T@a+b[1:]])
    start=np.r_[np.log(y.mean()/(1.-y.mean())),np.zeros(X.shape[1])]
    result=minimize(run,start,jac=True,method='L-BFGS-B',options={'ftol':1.e-12,'maxiter':500,'maxcor':20,'gtol':1.e-6})
    grad=float(abs(run(result.x)[1]).max())
    need(result.success and grad<.1,'fit '+str((result.message,grad)))
    b=result.x[1:]/scale
    return np.r_[result.x[0]-loc@b,b],float(result.fun),grad
def probabilities31(A):
    denom=np.logaddexp(0.,logsumexp(A,axis=0))
    return expit(A),np.exp(A-denom)
def transfer31(q,log):
    m=sites31();sides=sides31(m);dev,cols=sides['development'];test,held=sides['evaluation']
    need(not np.intersect1d(cols,held).size and not np.intersect1d(dev,test).size,'partition')
    rows=readcsv16(M31)
    need(not {rows[v]['family']for v in m['ids'][cols]}&{rows[v]['family']for v in m['ids'][held]},'family')
    a=panel28(S31);h=panel28(H31)
    labels=(dev[:,None]==m['owner'][cols]).ravel().astype(float)
    curves=[];cases=[];pan={};info={}
    for j,(key,methods)in enumerate(CHOICE31.items()):
        X={k:(a[k]if k in a else h[k])for k in methods}
        b,loss,grad=fit31(matrix31(methods,X,dev,cols),labels)
        info[key]=dict(loss=loss,maxGradient=grad)
        pan[key+'_coeff']=b
        F=np.full((164,8208),b[0],float)
        for k,tag in enumerate(methods):
            for t,v in enumerate(basis31(X[tag])):F+=v.astype(float)*b[4*k+t+1]
        pan[key]=F
        for pool,(ids,ix)in sides.items():
            independent,competitive=probabilities31(F[np.ix_(ids,ix)])
            need((competitive<=independent+1.e-12).all(),'monotone')
            for op,s in [('alone',independent),('compete',competitive)]:
                detail,r=metrics31(s,ids,ix,m,pool,key,op)
                cases.extend(detail);curves.append(r)
        log(key,j+1,len(CHOICE31))
    archive20(G31,**pan)
    return dict(fits=info,developmentRows=len(cols),developmentTargets=len(dev),developmentPositive=int(labels.sum()),
       evaluationRows=len(held),evaluationTargets=len(test),limit='Only evaluation excludes both training targets and their rival families. All-catalog stress includes training overlap. Enrollment names are visible support. No per-target offsets, no historical labels from evaluation during fitting. These are proxy responses, never model probabilities or parameter edits.'),cases,curves
if __name__=='__main__':
    stage31(G31,transfer31,dict(table=CHOICE31,primary='condition vs noProduct, spelling and one. Compare native gate,up,z and controls with same expansion. Preregister all variants, no choice after opening.',
       formula='Features per source: best cosine against two scientific anchors, against two common anchors, max, product. Fit single L2 penalized class-independent logistic curve, total loss + .5 sum standardized coefficients squared, bias free, no reweighting. Development family rows only vs development keys. No separate target intercepts. Compare sigmoid of each score vs softmax across keys with reject logit 0 on same scores. No tuned thresholds.',
       test='All histories as positive for their registered object, all others negative, incl support. Primary comparison is strict ordered and protected targets on isolated evaluation families. Also same comparison on all 8208 for stress. Condition must exceed spelling and single pair on held order by .05 with paired family lower bound >0, improve over noProduct, pass global gate for promotion. No change in rank expected under competitive denominator.'),[M31,S31,H31],['p4531_static.py'])
