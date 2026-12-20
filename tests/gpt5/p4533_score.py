"""Distinct settings: global background, within-genus and positive forecasting."""
import p4524_base
from p4533_base import *
def metric33(V,L,mask):
    R=np.where(mask[None,:,:],L,-np.inf)
    X=np.where(mask[None,:,:],V,-np.inf)
    true=R.argmax(2)
    tied=np.partition(R,-2,axis=2)[:,:,-2]>=R.max(2)-1e-7
    held=np.take_along_axis(X,true[:,:,None],axis=2)
    rank=(X>=held-1e-7).sum(2)
    ok=(rank==1)&~tied;five=(rank<=5)&~tied
    return ok,five,rank,true,tied
def score33(q,log):
    m=panel28(M33);e=panel28(E33);f=panel28(F33);data=book(F33)
    ids,b=panels33(m,'evaluation');r=readcsv16(M31);cases=[];rows=[];details={};pan={}
    truth=e['evaluationTruth'];p=e['evaluationPositive'];same=e['evaluationSame']
    harmful=truth.max(2)>=np.repeat(p[:,:,0],2,0)-1e-7
    gains=[]
    for label in ('all','genus'):
        region=same.sum(1)>=2 if label=='genus'else np.ones(len(ids),bool)
        mask=same[region] if label=='genus'else np.ones_like(same)
        W=family33(ids[region]);effects={}
        for name in data['methods']:
            V=f[name][:,region]
            ok,five,rank,true,tied=metric33(V,truth[:,region],mask)
            pan[label+'_'+name]=rank
            effects[name]=ok.astype(float)
            for step,group in enumerate([slice(None),slice(0,None,2),slice(1,None,2)]):
                u=ok[group];j=five[group];z=rank[group]
                rows.append(dict(region=label,method=name,visible=['both','taxon','alias'][step],n=int(u.size),
                     top=int(u.sum()),five=int(j.sum()),truthTies=int(tied[group].sum()),median=float(np.median(z)),
                     allForOne=int(u.all(0).sum()),ever=int(u.any(0).sum()),
                     harmHit=int((u&harmful[group][:,region]).sum())if label=='all'else '',
                     harm=int(harmful[group][:,region].sum())if label=='all'else ''))
            if label=='all':
                for t,i in enumerate(ids):
                    for h in range(6):
                        cases.append(dict(method=name,code=r[i]['code'],h=h,truth=r[b[true[h,t]]]['code'],
                           forecast=r[b[V[h,t].argmax()]]['code'],rank=int(rank[h,t]),hit=bool(ok[h,t]),harm=bool(harmful[h,t])))
        for key in effects:
            v=effects['mixed']-effects[key];row=dict(region=label,baseline=key)
            ci21(row,'gain',W@v.mean(0))
            for j in range(2):ci21(row,'v'+str(j),W@v[j::2].mean(0))
            gains.append(row)
        log(label,len(gains),16)
    W=family33(ids);summary=[];actual=np.repeat(p,2,axis=0)
    for z,target in enumerate(['logPositive','flowerMargin']):
        E={name:abs(f[name+'Positive'][:,:,z]-actual[:,:,z])for name in data['positive']}
        for name,x in E.items():
            row=dict(target=target,method=name)
            ci21(row,'mae',W@x.mean(0))
            ci21(row,'gain',1.-(W@E['mixed'].mean(0))/(W@x.mean(0)))
            summary.append(row)
    archive20(S33,**pan)
    return dict(gains=gains,positive=summary,limit='All six cells per target share supports. Intervals resample families, do not include training variability. Spelling ties in top k scored by worst rank. Genus restriction has different truth. Harm on all is defined relative to hidden primary score, not edited output.'),cases,rows
if __name__=='__main__':stage33(S33,score33,'Score all locked forecasts, rank by maximum possible rank under ties. Paired intervals by family.',[M33,F33,E33])
