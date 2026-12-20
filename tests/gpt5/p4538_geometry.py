"""Three pairings versus 330 directed assignments. Frozen 2+2 comparison across registers."""
import p4524_base
from p4538_pairs import *
SPLIT38=[(1,2,3),(2,1,3),(3,1,2)]
VIEWS38=dict(taxon=[0,1],alias=[2,3],joint=[0,1,2,3])
def geometry38(X,c,d):
    M=np.stack([(X[:,0]+X[:,s])-(X[:,r]+X[:,t])for s,r,t in SPLIT38],axis=1)
    # Maximize between-group distance or best directed score before consulting references.
    E=(M*M).sum(-1)
    width=np.ptp(M,axis=-1);chosen=top38(width.swapaxes(1,2))
    hi=top38(M[:,0]);lo=top38(-M[:,0])
    r=np.arange(len(c));T=M[r,:,:,c]-M[r,:,:,d]
    direct=(hi==c[:,None])&(lo==d[:,None])
    flags=np.stack([(chosen==0)&direct,direct,
        T[:,0]>np.abs(T[:,1:]).max(1)+EPS38,T[:,0]>EPS38],2)
    return E,flags
def share38(E,js):
    score=E[:,:,js].mean(-1)
    top=score.max(1,keepdims=True)-score<=EPS38
    return top[:,0]/top.sum(1),top.sum(1)>1
def qweight38(m,a,mask):
    gen=m['gen'][a[mask,0]];gold=m['gold'][a[mask]]
    g,start,gi=np.unique(gen,return_index=True,return_inverse=True)
    f=m['family'][a[mask,0]][start]
    groups,ix,n=np.unique(np.stack([gi,gold[:,0],gold[:,2]],1),axis=0,return_inverse=True,return_counts=True)
    w=1./n[ix]/np.bincount(groups[:,0])[gi]
    need(np.allclose(np.bincount(gi,weights=w),1),'balance')
    W=draw14(f);W/=W.sum(1,keepdims=True)
    return g,gi,f,w,W
def group38(q,log):
    j=panel28(J36);m=panel28(M34);a=j['quartets'];c=j['c'];d=j['d'];N=len(a)
    need(N==149777 and (m['gold'][a]==np.stack([c,c,d,d],1)).all(),'gold')
    fields=fields38();data={};rows=[];cases=[]
    old=panel28(G37)['original']
    for key,X in fields.items():
        ee=[];ff=[]
        for lo in range(0,N,4096):
            sl=slice(lo,lo+4096)
            E,F=geometry38(X[a[sl]].reshape(-1,4,4,11).astype(float),c[sl],d[sl])
            ee.append(E);ff.append(F)
        data[key]=np.concatenate(ee);data[key+'Flags']=np.concatenate(ff)
        log(key,len(ee),len(ee))
    tags=['blind','givenSplit','givenHues','givenBoth']
    for scope in ['primary','noWhiteYellow','strong']:
        mask=j[scope];g,gi,f,w,W=qweight38(m,a,mask)
        def pool(L):return np.bincount(gi,weights=L*w)
        for view,js in VIEWS38.items():
            prev=pool(share38(old[mask],js)[0]);lex=pool(share38(data['spelling'][mask],js)[0])
            for key in fields:
                mass,tie=share38(data[key][mask],js)
                flag=data[key+'Flags'][mask][:,js]
                exact=flag.all(1)
                result=dict(scope=scope,method=key,view=view,n=len(mass),genera=len(g),families=len(set(f)),
                    hits=int(exact[:,0].sum()),hitGenera=len(np.unique(gi[exact[:,0]])),hitSpecies=len(np.unique(a[mask][exact[:,0]])))
                ps=pool(mass)
                stats=dict(share=ps,tie=pool(tie),overChance=ps-1/3,top=prev,overTop=ps-prev,overSpelling=ps-lex,
                    cell=pool(flag[:,:,0].mean(1)),**{tag:pool(exact[:,k]) for k,tag in enumerate(tags)})
                boot=W@np.stack(list(stats.values()),1)
                for ix,key1 in enumerate(stats):summarize38(result,key1,boot[:,ix])
                rows.append(result)
                if scope=='primary':
                    for t,name in enumerate(g):
                        cases.append(dict(method=key,view=view,genus=name,family=f[t],**{k:v[t]for k,v in stats.items()}))
        log(scope,len(mask),len(mask))
    archive20(G38,**data)
    return dict(frozen=SPEC38['quartet'],tags=tags,group='Mean squared centroid separation over selected cells. Ties share credit. 1/3 exact expected share by exchangeability.',
        assignment='Among three splits, choose maximal contrast range. Assign extreme hues. Require all chosen cells correct without ties. Given split keeps hues unknown. Given hues keeps partition and side unknown. Given both only chooses side. All counts are overlapping.'),cases,rows
if __name__=='__main__':stage38(G38,group38,SPEC38['quartet'],[P38],['p4538_pairs.py','p4537_grouping_v2.py','p4536_quartet.py'])
