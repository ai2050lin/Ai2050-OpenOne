"""Post-hoc diagnostics, never used as forecasts. Distinguish a common offset from an object-specific change."""
from p4689_review import *
def diagnostic(tag,field):
    rows,y,p=load(tag,field)
    ans={}
    for f in [1,2]:
        i=np.array([j for j,r in enumerate(rows)if r['frame']==f])
        j=i-2*f
        u=y[i,0]
        shift=u-y[j,0]
        role=np.array([2*rows[k]['version']+rows[k]['role']for k in i])
        family=np.array([rows[k]['family']for k in i])
        targetorder=u.argsort(-1)
        def stats(a):
            return dict(mae=np.mean(abs(gap(a,targetorder)-gap(u,targetorder))),hits=int((u.argmax(-1)==a.argmax(-1)).sum()))
        x=p['14'][i,0]; v=p['14'][j,0]
        a=x.copy(); b=x.copy(); c=x.copy()
        for l in set(role):
            inside=role==l
            a[inside]+=(u-x)[inside].mean(0)
            b[inside]+=(shift-(x-v))[inside].mean(0)
            for cat in set(family):
                extra=inside&(family!=cat)
                c[inside&(family==cat)]+=(u-x)[extra].mean(0)
        detail=dict(sealed=stats(x),withoutRoleMeanError=stats(a),withoutShiftError=stats(b),
                    usingOtherHeldoutFamilies=stats(c))
        for h,key in enumerate(arms[:y.shape[1]]):
            if not h:continue
            d=y[i,h]-u
            ad=p['14'][i,h]-x
            detail[key]=dict(realRMS=np.sqrt(np.mean(d*d)),effectPredictionRMSE=np.sqrt(np.mean((d-ad)**2)),
                             ifInitialKnown=flip(u,y[i,h],u,u+ad))
        ans[f]=detail
    write(B/f'{tag}_{field}_diagnostic.json',ans)
if __name__=='__main__':
    for tag in sys.argv[1:]or models:
        for field in ['food','plant']:diagnostic(tag,field)
