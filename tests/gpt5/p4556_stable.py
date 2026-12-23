"""Directly count per-owner repeated retrieval, conditioned on eligible candidate pools."""
import re
from p4556_identification import *
def lexical(names,k):
    seq=[re.sub('[^a-z]','',w.lower()) for w in names]
    tok=[Counter(x[j:j+k]for j in range(len(x)-k+1))for x in seq]
    keys=sorted(set().union(*tok))
    return unit(np.array([[q[y]for y in keys]for q in tok],float))
def winners(X):
    v=X-X.diagonal()[:,None];return (v.max(1)<1.e-7)/(np.abs(v)<1.e-7).sum(1)
def run(d,store):
    mat=data();sub=mat['subjects'];n=len(sub);labels=[w for v in sub for w in v['names'][::-1]];forms=np.arange(n*2).reshape(n,2)
    one,two=[lexical(labels,k)for k in [1,2]]
    result=[];allrows=[]
    main=field('internal');other=field('focus');edge=main['edges']
    require(np.array_equal(edge,other['edges']),'edge indexing')
    grid=np.full((n,n),-1,int);grid[tuple(edge.T)]=np.arange(len(edge))
    fields={'old':main['gram16'][0,0].astype(float),'new':other['gram16'][0,0].astype(float),
        'cut':main['gram16'][1,0].astype(float),'emb':main['gram0'][0,0].astype(float)}
    def calc_ranks(keys,method):
        trials={k:np.zeros((n,2,2))for k in fields};extra=np.zeros((n,2,2));chance=np.zeros(n)
        for label in sorted(set(keys)):
            i=np.flatnonzero(keys==label);m=len(i)
            if m<4:continue
            chance[i]=1/m
            H=np.eye(m)-np.ones((m,m))/m if method=='centered'else np.eye(m)
            for r in range(2):
                for j,gram in enumerate([one,two]):
                    a=unit(H@gram[forms[i,r]]);b=unit(H@gram[forms[i,1-r]])
                    extra[i,r,j]=winners(a@b.T)
                for k,S in fields.items():
                    v=S[grid[np.ix_(i,i)]]
                    for f in range(2):
                        a,b=2*f+r,2*(1-f)+1-r
                        def cross(x,y):return H@v[:,:,x,y]@H
                        q=cross(a,b)/np.sqrt(np.outer(np.diag(cross(a,a)),np.diag(cross(b,b))).clip(1.e-18))
                        trials[k][i,f,r]=winners(q)
        return trials,extra,chance
    candidates={v['code']for v in p55.table('candidates','candidates')}
    for same,method in product([False,True],['raw','centered']):
        keys=np.array([v['genus']+(':'+str(v['gold'])if same else '')for v in sub])
        trials,extra,chance=calc_ranks(keys,method)
        ids=np.flatnonzero(chance>0)
        for j in ids:
            s=sub[j]
            if same:continue
            full=all((trials[k][j]==1).all()for k in ['old','new'])
            allrows.append(dict(code=s['code'],genus=s['genus'],n=round(1/chance[j]),part=s['part'],chosen=int(s['code']in candidates),
                             method=method,native=int(trials['old'][j].sum()),focus=int(trials['new'][j].sum()),both=int(full),
                             cut=int(trials['cut'][j].sum()),emb=int(trials['emb'][j].sum())))
        for g,b,agg in sets([sub[h]for h in ids]):
            i=ids[b];z={k:v[i].mean((1,2))for k,v in trials.items()}
            raw=trials['old'][i];new=trials['new'][i]
            win=(raw==1).all((1,2))&(new==1).all((1,2))
            a=extra[i,:,0].mean(1);b2=extra[i,:,1].mean(1)
            result.append(add(dict(**g,same=int(same),method=method,nAll=int(win.sum())),agg,
                dict(**z,one=a,two=b2,vsL=z['old']-a,vsB=z['old']-b2,vsCut=z['old']-z['cut'],chance=chance[i],all8=win),{}))
    for name,v in [('owners',allrows),('results',result)]:check41(d,name+'.csv',v,store)
if __name__=='__main__':
    spec=dict(SPEC,question="Post hoc stricter external identification; all four opposite-prefix directions for each of the original and new focus frames. Check character histogram alternatives, separately restrict candidate pool to same registered color (external scoring diagnostic only). All available genus pools of at least 4 members, use query itself as correct match across different forms. Not independent, no new training.")
    calc(protocol('stable',spec,['internal','identification','stable'],['focus','identify']),run)
