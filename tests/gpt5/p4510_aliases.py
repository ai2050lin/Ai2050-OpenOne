"""Original (F) rows only. Predict the other name against the same-color sister species."""
from p4510_scores import *
AL=BASE10/'aliases'
def matrices(log):
    sums={}
    for l in (31,32,33):
        z=f64(np.load(D10/f'z{l}.npy',mmap_mode='r')[:,0]).astype(float)
        ix=np.load(D10/f'rank{l}.npz')
        for name,i in [('k128',ix['order'][:128]),('norm',ix['by_norm'][:128]),('random',ix['random'][:128]),('all',slice(None))]:
            a=z[:,i];k=a@a.T
            sums[name]=sums.get(name,0)+k
            yield 'B'+str(l),name,k
        log('natural '+str(l),l-30,4)
    for key,k in sums.items():yield 'joint',key,k
    log('joint',4,4)
def evaluate(q,log):
    old=lines(identity.D);ok=jt.rowsets(q)
    data={};summary={};rows=[];tab=[]
    for layer,key,K in matrices(log):
        n=np.sqrt(K.diagonal());need(n.min()>0,'norm')
        Y=identity.centered(q,K/n[:,None]/n[None,:])
        for j,frame in enumerate(FRAMES):
            i=np.where(np.arange(680)%8<4)[0]+680*j
            m=Y[np.ix_(i,i)]
            contrast=m+Y[np.ix_(i^4,i^4)]-Y[np.ix_(i,i^4)]-Y[np.ix_(i^4,i)]
            for label,x in [('flower',m),('difference',contrast)]:
                title=frame+'_'+label
                data.setdefault((title,layer),{})[key]=identity.compare(x)
    for (title,layer),v in data.items():
        cases=[row for row in old if row['case'].startswith(title+'_')]
        def previous(k):
            y=np.array([row[k] for row in cases])
            return (np.where(abs(y)<=1e-9,0,np.sign(y))*.5+.5).reshape(85,4)
        cmp={k:previous(k) for k in ['spelling','embedding','E27']}
        for key,(acc,h) in v.items():
            base=cmp.copy()
            if key=='k128':base.update({k:v[k][0] for k in ('norm','random','all')})
            w=identity.summary(q,acc,base,ok)
            summary.setdefault(title+'_'+layer,{})[key]=w
            tab.append(dict(label=title,layer=layer,method=key,strict=w['strict'],stable=w['known'],
                    correct=w['individual'],gain=w['gain']['E27'][0],passed=w['qualified']))
        for i,r in enumerate(cases):
            rows.append(dict(case=r['case']+'_'+layer,stable=bool(ok[i//4]),**{k:float(z[1].ravel()[i]) for k,z in v.items()}))
    return summary,rows,tab
if __name__=='__main__':run_stage(AL,evaluate)
