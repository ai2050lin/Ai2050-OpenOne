"""P4560 supplementary unilateral experiment. Only query representation changes, gallery fixed."""
from p4560_measure import *
FINAL='a59cfe05bd99d42e4b9bcc9f4790aa02a1767335918d08797b624c8975015e62'
def normal(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1.e-12)
def run(d,store):
    a,rows,ix=bank();k=field('kernel');fold=k['fold'];ext=field('expand');groups=ext['groups'];sub=ext['avail']
    arm=read(D/'early/offline_plan.json')['design']['arms']
    labels=['frozen','separate','native']
    hits=np.zeros((4,3,6,334,10,4));rr=np.zeros_like(hits)
    summary=[];members=[]
    for place,l in enumerate([8,12,16,20]):
        x=normal(pool(l).astype(float).reshape(334,2,2,6,-1).reshape(334,4,6,-1))
        for n,(f,g)in enumerate(groups):
            m=(fold==f)|(fold==g);test=np.flatnonzero(m)
            require(np.array_equal(m,sub[:,n]),'group')
            tr=x[~m].mean(0);te=x[m]
            for j in range(4):
                dest=te[:,j^3,0];z=te[:,j]
                gallery=normal(dest-tr[j^3,0])
                for b,(left,right)in enumerate([(normal(z-tr[j,0]),gallery),(normal(z-tr[j]),gallery),(z,dest)]):
                    score=(left.reshape(-1,5120)@right.T).reshape(len(z),6,-1).transpose(1,0,2)
                    gap=score-score.diagonal(axis1=1,axis2=2)[:,:,None]
                    ties=(abs(gap)<1.e-7).sum(-1)
                    hits[place,b,:,:,n,j][:,test]=(gap.max(2)<1.e-7)/ties
                    rr[place,b,:,:,n,j][:,test]=(gap>=1.e-7).sum(2)+1+(ties-1)*.5
        require(np.array_equal(hits[place,0,0],ext['F'+str(l)])and np.array_equal(hits[place,1,0],hits[place,0,0]),'F')
        for label,mask in [('strict',k['strict']),('all',nowcase()[2]['pool'])]:
            for meta,i,agg in records(a,mask):
                for b,method in enumerate(labels):
                    u=hits[place,b].sum((2,3))[:,i]/16
                    for j,key in enumerate(arm):
                        summary.append(add(dict(**meta,sample=label,layer=l,method=method,arm=key),agg,dict(hit=u[j],loss=u[0]-u[j],
                            early=u[4]-u[2],later=u[5]-u[3],compare=u[3]-u[2]),{}))
    for i in np.flatnonzero(k['strict']):
        for b,name in enumerate(labels):
            for j,key in enumerate(arm):
                y=hits[:,b,j,i]
                members.append(dict(code=a[i]['code'],method=name,arm=key,total=int((y==1).sum()),worst=float(rr[:,b,j,i].max()),
                    scientific=int((y[:,:,:2]==1).sum()),alternative=int((y[:,:,2:]==1).sum()),byLayer=(y==1).sum((1,2)).tolist()))
    report(d,store,dict(summary=summary,members=members))
    pack(d,'field.npz',dict(hit=hits,rank=rr),store)
if __name__=='__main__':
    require(sha(D/'final.json')==FINAL,'manifest')
    main=read(D/'final.json')
    require(all(sha(HERE/key)==h for key,h in main['code'].items()),'scripts')
    for tag,h in main['success'].items():require(verify(tag)==h,tag)
    spec=dict(SPEC,parentFinal=FINAL,method='Supplement after expand. Reuse all saved 334 query arms, hold F gallery fixed in every two-fold panel. Unilateral scoring. Primary use clean F training mean for both gallery and query normalizations. Sensitivity own intervention mean for query, identity raw unit cosine. Report opposite register and focus in all panels, query accuracy drop vs F and prefix control. Require paired positive bounds at hs16 AND hs20, subject to secondary selection and no interpretation as autonomous memory. Do not infer population from selected cases.')
    p=protocol('fixed',spec,['measure'],['expand','early','kernel']);p['code']['verify_p4560.py']=sha(Path(__file__))
    calc(p,run)
    print(verify('fixed'))
