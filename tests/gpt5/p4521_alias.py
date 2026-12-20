"""Given the same species pair, do observed response differences predict another naming system?"""
from p4521_views import *
def cache21(x,t):
    # 5 frames. Use only the other four, or all twenty one-to-one disjoint frame forecasts.
    mu=(x.sum(1,keepdims=True)-x)/4
    s=np.square(x).mean((1,2));y=np.square(t).mean((1,2))
    xy=(mu*t).mean((1,2));ss=np.square(mu).mean((1,2))
    return np.column_stack([s,y,xy,ss])
def avg21(m,pairs,table):
    return np.mean([table[g].mean(0)for k,g in groups20(m,pairs)],0)
def alias21(q,log):
    m,z,f,p,h,tr,te=data21()
    arr=np.load(V21/'local/panel.npz');X=arr['x']
    others=channels16(m)[2];sc=zero16(z[others,:11].astype(float))
    need(sc.shape==(len(m['alt']),5,11),'names')
    alt={};counts={}
    for kind in ['syn','changed','sameGenus','noShare']:
        by=defaultdict(list)
        for k,r in enumerate(m['alt']):
            if r['kind']!='syn':continue
            if kind=='changed' and r['sameGenus']!='False':continue
            if kind=='sameGenus' and r['sameGenus']!='True':continue
            if kind=='noShare' and int(r['sharedTax'])+int(r['sharedCommon']):continue
            by[r['j']].append(k)
        y=np.full((len(X),5,11),np.nan)
        for j,ix in by.items():y[j]=sc[ix].mean(0)
        alt[kind]=y
        counts[kind]=[sum(len(by[j])for j in te),int(np.isfinite(y[te,0,0]).sum())]
    source=dict(science=X[:,0],common=X[:,1],both=X.mean(1),**alt)
    specs=[('science','science'),('common','common'),('science','common'),('common','science')]
    specs+=[(a,b) for b in alt for a in ['science','common','both']]
    rows=[];cases=[];missing=[];preds={};ratios={}
    for origin,dest in specs:
        base='syn' if dest in alt else dest
        x=source[origin];y=source[dest]
        train=pairing21(m,[j for j in tr if np.isfinite(source[base][j,0,0])])
        if len(train)==0:missing.append([origin,dest]);continue
        pairs=pairing21(m,[j for j in te if np.isfinite(y[j,0,0])])
        if len(pairs)==0:missing.append([origin,dest]);continue
        i,j=train.T
        coef=avg21(m,train,cache21(x[i]-x[j],source[base][i]-source[base][j]))
        i,j=pairs.T
        data=cache21(x[i]-x[j],y[i]-y[j])
        # Negative congener control: rotate entire source across all eligible members of a genus.
        rot=np.arange(len(x))
        for _,ids in bygen17(m,[j for j in te if np.isfinite(y[j,0,0])]):
            rot[ids]=np.roll(ids,1)
        wrong=cache21(x[rot[i]]-x[rot[j]],y[i]-y[j])
        D,n=dist21(m,pairs,np.hstack([data,wrong]))
        for which,col in [('one',0),('otherFour',3)]:
            scale=max(0.,float(coef[2]/coef[col]))
            r=dict(source=origin,target=dest,mode=which,trainPairs=len(train),trainGenera=len(groups20(m,train)),scale=scale,**n)
            R=(2*scale*D[:,2]-scale**2*D[:,col])/D[:,1]
            false=(2*scale*D[:,6]-scale**2*D[:,col+4])/D[:,5]
            for tag,v in [('R',R),('wrong',false),('gain',R-false),('coherence',2*D[:,2]/(D[:,0]+D[:,1])),
                         ('unscaled',(2*D[:,2]-D[:,col])/D[:,1]),('oracle',np.maximum(D[:,2],0)**2/(D[:,col]*D[:,1]))]:
                ci21(r,tag,v)
            rows.append(r)
        for k,(u,v)in enumerate(pairs):
            cases.append(dict(source=origin,target=dest,A=m['a'][u]['taxon'],B=m['a'][v]['taxon'],family=m['a'][u]['family'],genus=m['a'][u]['genus'],
                sourceSq=data[k,0],targetSq=data[k,1],dot=data[k,2],meanSq=data[k,3],wrongDot=wrong[k,2]))
        if dest=='syn' or dest in ('science','common'):
            preds[origin+'_'+dest]=(x[te].sum(1,keepdims=True)-x[te])*scale/4
            ratios[origin+'_'+dest]=scale
    archive20(A21,**preds,test=te)
    log('paired alias',1,1)
    return dict(counts=counts,missing=missing,scales=ratios,limit='Third-name transfer uses only pairs with aliases for both endpoints. Label-independent fits on 18 discovery families only, but names and cases previously seen. Wrong control is a derangement, not a calibrated null. Oracle uses the evaluation pairs and is an upper bound for one nonnegative multiplier only.'),cases,rows
if __name__=='__main__':
    stage21(A21,alias21,'One frozen nonnegative scalar from discovery genera for each source to target. Held test: forecast one target frame from four disjoint source frames, plus each single frame. No fit using evaluation. Whole-source within-genus cyclic derangement. Use all alternate scientific names averaged within endpoint as third-name target, both endpoints required. Report changed genus, unchanged and zero shared tokens, same discovery multiplier. Both-source predictions only for third names. Positive R>.10, 95% lower>0 vs zero and gain>.05 vs wrong plus signal after removing shared spelling. Subsets with no pairs report missing.',[V21],['p4521_views.py'])
