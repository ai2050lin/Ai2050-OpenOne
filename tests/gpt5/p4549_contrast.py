"""Exploratory: separate a single target's information from four-query contrast and order bias."""
import p4549_base
from p4549_solo import *
from p4549_rank import signed,uniform
def get(part):
    m=cases()[part]['items'];n=len(m)
    x=np.load(D/('test' if part=='eval' else 'discover')/'local/field.npz')['heads'][:8*n,...,0]
    return m,x.reshape(n,2,2,2,40,40,3)
def extraction(x,spec):
    l,h,s=np.array(spec).T
    return x[:,:,:,:,l,h,s].astype(float)
def fit(x,y,wt):
    # Each pair contributes four queries, half to each label.
    n=len(x);x=x.reshape(n*4,-1);w=np.repeat(wt/4,4)
    a=w@x;std=np.sqrt(w@((x-a)**2));std[std<1e-8]=1.
    x=(x-a)/std
    coef=np.linalg.solve(x.T@(w[:,None]*x)+np.eye(x.shape[-1]),(w*np.tile([1.,-1.,-1.,1.],n))@x)
    return ((y-a)/std)@coef,a,coef/std
def run(d,store):
    train,u=get('dev');mat,v=get('eval')
    w=uniform(train);pan=read(D/'freeze/local/freeze.json')['heads']
    signs=np.array([[1.,-1.],[-1.,1.]])
    tables0=[];params=[];fields={};summ=[];curves=[]
    # Ordered slots are observations, not a feature. Reference answers unused.
    for name in ['early','ctrl','late','lateCtrl']:
        a=extraction(u,pan[name]);b=extraction(v,pan[name])
        for r in range(2):
            clean=b[:,r].mean(-1)
            intercept=clean.mean((1,2))
            lst=(clean[:,0]-clean[:,1]).mean(1)/2
            cue=(clean[:,:,0]-clean[:,:,1]).mean(1)/2
            match=signed(clean[:,None])[:,0]
            Z=np.stack([intercept,lst,cue,match],1)
            total=(clean*clean).mean((1,2))
            require(np.allclose(sq(Z),total),'factorial')
            pred,off,coef=fit(a[:,r],b[:,r],w)
            for (l,h,s),c,y in zip(pan[name],off,coef):params.append(dict(model=name,reg=r,l=l,h=h,s=s,center=c,weight=y))
            fields[name+str(r)]=np.stack([clean,pred],-1)
            rr=dict(raw=clean,center=clean-off.mean(),ridge=pred)
            for tag,mask in sets49(mat).items():
                use=np.flatnonzero(mask);batch=[mat[j]for j in use];agg=group49(batch)
                prefix=dict(panel=name,reg=r,group=tag,**meta49(batch))
                row=dict(**prefix)
                ratios(row,agg,**{col:(Z[use,i]**2,total[use])for i,col in enumerate(['position','list','cue','match'])})
                tables0.append(row)
                for typ,y in rr.items():
                    raw=score49(clean[use]*signs)
                    f=score49(y[use]*signs)
                    val=dict(rate=f.mean((1,2)),gain=(f-raw).mean((1,2)),all4=(f==1).all((1,2)),far=f[:,[0,1],[0,1]].mean(1),near=f[:,[0,1],[1,0]].mean(1))
                    summ.append(summary49(dict(**prefix,method=typ),agg,val))
    # One frozen equivalent budget per block, unchanged regularization. Do not tune on this curve.
    full=uniform(mat)
    for l in range(40):
        for r in range(2):
            for s in range(3):
                test=v[:,r,:,:,l,:,s].astype(float)
                pred=fit(u[:,r,:,:,l,:,s].astype(float),test,w)[0]
                curves.append(dict(block=l,reg=r,site=s,rate=full@score49(pred*signs).mean((1,2)),four=full@(pred*signs>0).all((1,2)),raw=full@score49(test.mean(-1)*signs).mean((1,2))))
    for name,a in [('factor',tables0),('single',summ),('params',params),('layers',curves)]:check41(d,name+'.csv',a,store)
    pack(d,'pred.npz',fields,store)
    print(len(tables0),len(summ),len(curves))
if __name__=='__main__':
    p=dict(scope=SPEC49['scope'],posthoc=True,method='Posthoc diagnostic after seeing aggregate raw odds. Decompose original log-odds mean over eight at pair level by balanced factorial expansion into fixed slot, list order, target name, match interaction. Report total energy shares. Learn mean bias and unit ridge (lambda 1, weighted mean loss, no tuning) on original 144 development pairs per register, applied to single prompt using only the frozen eight log odds. Diagnostic also for 40-head same-site fits per block, no inference from scan. Compare to raw, controls and no-trigram same-color. No claim of native deployment.')
    calc(protocol('contrast',p,['solo','rank','contrast'],['roster','freeze','test','scored']),run)
