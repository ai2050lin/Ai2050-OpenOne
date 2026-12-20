"""Derivatives through each suffix vs actual within-genus contrasts in another layout."""
from p4519_attention import *
T19=BASE19/'transfer_fixed'
def transfer19(q,log):
    m,p,h,tr,te=addresses19()
    Q=np.load(R18/'local/panel.npz')['basisQ']
    J=np.load(J19/'local/partial.npz')
    order=book(J19)['order']
    data=act18(29)[0][h][:,:,:,[14,10]].astype(float).reshape(*h.shape,256)
    up=np.load(TR17/'local/projection.npz')['measured'][h][:,:,:,1,:2].astype(float)
    pairs=pairs19(m,p,h,te);i,j=pairs.T
    group=defaultdict(list)
    for ix,a in enumerate(i):group[group16(m,a)].append(ix)
    g=[(k,np.array(ids))for k,ids in group.items()]
    fam=[k[0]for k,a in g]
    diff=data[i]-data[j];dst=up[i]-up[j]
    projected=(diff@Q)@Q.T
    def shape(tag):return J[tag].reshape(*h.shape,2,256).astype(float)
    def response(grad,v=diff):
        return np.einsum('ijknm,ijkm->ijkn',(grad[i]+grad[j])*.5,v)
    def sq(z):return (z*z).sum(-1)
    def share(x,y):
        return ci16([float(x[a].sum()/y[a].sum())for k,a in g],fam)
    components={};rows=[];report=[];total=shape(order[-1]);den=response(total)**2
    prev=None
    for idx,tag in enumerate(order):
        grad=shape(tag)
        focus=grad@Q;gu=sq(grad);plane=sq(focus);oblique=gu-plane
        need(oblique.min()>-1.e-7,'plane mass')
        for r,role in enumerate(['taxon','common']):
            for u,unit in enumerate([9998,7339]):
                frac=ratings19(te,m,(oblique[te,r,:,u]/gu[te,r,:,u]).mean(-1,keepdims=True))[0][:,0]
                pred=response(grad)[:,r,:,u]
                residual=response(grad,diff-projected)[:,r,:,u]
                change=pred if prev is None else pred-prev[:,r,:,u]
                row=dict(stage=tag,unit=unit,source=role)
                for key,v in [('nullGrad',ci17(frac)),('nullNatural',share(residual**2,pred**2)),('stepVsFull',share(change**2,den[:,r,:,u]))]:
                    row[key],row[key+'Lo'],row[key+'Hi']=v
                rows.append(row)
        prev=response(grad)
        if idx%3==2:log(tag,idx+1,16)
    need(np.max(abs(response(shape('fixed'),diff-projected)))<1.e-5,'static null')
    # Equal budget controls with derivatives swapped by scientific/common name or a cyclic congener.
    other=np.arange(len(h))
    for _,inds in bygen17(m,te):other[inds]=np.roll(inds,1)
    feats=dict(fixed=response(shape('fixed')),normOnly=response(shape('norm34')),full=response(total),
        plane=response(total,projected),null=response(total,diff-projected),swapped=response(total[:,::-1]),other=response(total[other]),
        zeroOrder=dst)
    # swapped uses other naming system and is excluded for cross-name predictions.
    need(abs(feats['full']-feats['plane']-feats['null']).max()<1.e-8,'path')
    summary={}
    for r,srcName in enumerate(['taxon','common']):
        for s,dstName in enumerate(['taxon','common']):
            y=dst[:,s,::-1]
            tests={tag:v[:,r]for tag,v in feats.items()if tag!='swapped'or r==s}
            fit={name:predict17(x,y,g)[0] for name,x in tests.items()}
            for tag,v in fit.items():
                rec=dict(source=srcName,target=dstName,method=tag,pairs=len(pairs),genera=len(g),families=len(set(fam)))
                for key,a0 in [('R',v),('fullMinus',fit['full']-v)]:
                    rec[key],rec[key+'Lo'],rec[key+'Hi']=ci17(a0)
                report.append(rec)
            full=fit['full']
            gains=[ci17(full-fit[t])for t in ['fixed','other','plane']]
            summary[srcName+'_'+dstName]=dict(R=ci17(full),passed=bool(full[0]>.10 and ci17(full)[1]>0 and all(c[0]>.05 and c[1]>0 for c in gains)))
            log('forecast '+srcName+' '+dstName,13+r*2+s,16)
    archive19(T19,ij=pairs,**feats)
    return dict(fit=summary,interpretation='Ratios of squared norms of individual terms are not additive. Each step prepends another local branch to the same suffix, not a physical isolation. zeroOrder is actual source up, an observational reliability check.'),rows,report
if __name__=='__main__':
    stage19(T19,transfer19,dict(common=SPEC19,detail='Compare same-genus full-name differences, all evaluation pairs. Compute static fixed RMS, RMS derivative, then successive exact local Jacobian factors in reverse. Null fraction squared gradient norm and squared endpoint-average derivative action on real natural within-genus deltas, no effect claim. To predict opposite-layout B34 changes take mean of the two local derivatives in source form only. Compare direct, projection-only, other congener sensitivities. Cross-name never sees target features. zeroOrder compares actual source up. Fit nonnegative scalar out of family. Primary cases all include behavioral errors.'),[G19,J19,A19],['p4519_lookup.py','p4519_attention.py'])
