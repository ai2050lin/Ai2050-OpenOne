"""Post-hoc sensitivity across all ten two-fold panels. Same fixed scoring, no model inference."""
from p4560_retrieve import *
def run(d,store):
    a,r,ix=bank();k=field('kernel');fold=k['fold']
    groups=list(combinations(range(5),2));avail=np.zeros((334,10),bool);size=[]
    arrays={};summary=[];cases=[]
    for l in (0,8,12,16,20):
        z=np.load(SRC59/'retest/local/names0.npy',mmap_mode='r')[ix] if l==0 else pool(l)
        for j in range(1 if not l else 6):
            tag=['F','E','N03','N47','P03','P47'][j]+str(l)if l else 'emb'
            x=z[:,j].reshape(334,4,-1).astype(float);x/=np.linalg.norm(x,axis=2,keepdims=True)
            hits=np.zeros((334,10,4));ranks=np.zeros_like(hits)
            for h,(g1,g2)in enumerate(groups):
                avail[:,h]=m=(fold==g1)|(fold==g2);v=x[m]-x[~m].mean(0,keepdims=True)
                v/=np.linalg.norm(v,axis=2,keepdims=True)
                if l==0:size.append(int(m.sum()))
                for q in [0,1]:
                    y=v[:,q]@v[:,q^3].T
                    for t,w in [(q,y),(q^3,y.T)]:
                        gap=w-w.diagonal()[:,None];tie=(abs(gap)<1e-7).sum(1)
                        hits[m,h,t]=(gap.max(1)<1.e-7)/tie
                        ranks[m,h,t]=1+(gap>=1.e-7).sum(1)+.5*(tie-1)
            arrays[tag]=hits;arrays['r'+tag]=ranks
    require((avail.sum(1)==4).all(),'cross')
    poolmask=nowcase()[2]['pool']
    for l in [8,12,16,20]:
        for sample,ids in [('strict',k['strict']),('all',poolmask)]:
            for meta,i,agg in records(a,ids):
                def val(n):return arrays[n+str(l)][i].sum((1,2))/16
                f=val('F')
                summary.append(add(dict(**meta,sample=sample,layer=l),agg,dict(F=f,E=val('E'),early=val('N03'),late=val('N47'),
                    vsE=f-val('E'),vsEmb=f-arrays['emb'][i].sum((1,2))/16,vsRandom=f-(avail[i]/np.array(size)).sum(1)/4,
                    earlyDrop=val('P03')-val('N03'),lateDrop=val('P47')-val('N47')),{}))
    for j,h in enumerate(a):
        def total(tag):return int(sum((arrays[tag+str(l)][j]==1).sum()for l in [8,12,16,20]))
        row=dict(code=h['code'],strict=k['strict'][j],family=h['family'],gold=h['gold'],size=np.array(size)[avail[j]].tolist(),
            emb=int((arrays['emb'][j]==1).sum()),worst=int(max(arrays['rF'+str(l)][j].max()for l in [8,12,16,20])))
        for t in ['F','E','N03','N47','P03','P47']:row[t]=total(t)
        cases.append(row)
    report(d,store,dict(summary=summary,cases=cases));pack(d,'field.npz',dict(**arrays,avail=avail,groups=np.array(groups),size=size),store)
if __name__=='__main__':
    calc(protocol('expand',dict(SPEC,method='Post-result sensitivity for CEGR7, SABR8 and entire panel. Each fold joined in turn with each other. Readout from three remaining folds mean per form and frame. All species of two held folds compete. No parameters fitted to selected examples. Four reuses of each query, aggregate before family bootstrap; 64 decisions not independent. Compare early cuts. No confirmation status.'),['expand','retrieve','kernel','measure'],['retrieve','early','kernel']),run)
