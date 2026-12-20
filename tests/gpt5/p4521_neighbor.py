"""Disjoint old vs additional frames. Distinguish assignment of two candidates from global retrieval."""
from p4521_coverage import *
B21=ROOT21/'neighbor'
def neighbor21(q,log):
    items,qs,rows,ref,ids,z=stack21(q)
    math0=dict(a=[items[t]for t in ids])
    combos=pairing21(math0,range(len(ids)))
    pairs=np.array([(i,j) for i,j in combos if math0['a'][i]['gold']==math0['a'][j]['gold']])
    need(len(pairs)==64,'eligible')
    i,j=pairs.T;w=winner15(z,q)
    y=np.array([t['gold']for t in math0['a']])
    stable=(w==y[:,None,None]).all((1,2));mask=stable[i]&stable[j]
    scores=zero16(z[...,:11].astype(float));S=scores[i]-scores[j]
    def levels(l):
        fn='hs'+str(l)+'.npy'
        for path in [DG,RD,D21]:files15(path,[fn])
        start=po.load15(qs,l).reshape(-1,2,2,4,5120)[ids]
        ext=po.combine15(rows,np.load(D21/fn),np.load(RD/fn)).reshape(-1,3,2,4,5120)
        return B17(np.concatenate([start,ext],1)).transpose(0,2,1,3,4).astype(float)
    def compare(x):
        # Old two frames as source, the additional three as target. Both name directions.
        results=[];pick=[];score=[]
        for a in [0,1]:
            for src0,dst in itertools.product(range(2),range(2,5)):
                u=x[:,a,src0];v=x[:,1-a,dst]
                un=unit20(u-u.mean(0));vn=unit20(v-v.mean(0))
                sim=un@vn.T
                val=sim[i,i]+sim[j,j]-sim[i,j]-sim[j,i]
                # Exact ties for identical feature representations.
                ties=(un[i]==un[j]).all(1)|(vn[i]==vn[j]).all(1)
                val[ties]=0
                results.append(.5+.5*np.sign(val))
                hit=(sim.diagonal()==sim.max(1))/(sim==sim.max(1,keepdims=True)).sum(1)
                pick.append(hit)
                score.append((hit[i]+hit[j])*.5)
        return np.stack(results,1),np.stack(score,1),np.stack(pick,1)
    grid0={'colorScores':scores}
    from p4521_predict import gram21
    text=[s[k] for s in math0['a']for k in ['taxon','common']]
    char=gram21(text).reshape(len(ids),2,-1)
    grid0['characters']=np.repeat(char[:,:,None,:],5,axis=2)
    for k,l in enumerate([0,12,27,29,34,39]):
        mat=levels(l)
        if l in [0,12,29]:grid0['nameEnd'+str(l)]=mat[:,:,:,0]
        if l in [12,27,29,34,39]:grid0['answer'+str(l)]=mat[:,:,:,3]
        log('state'+str(l),k+1,7)
    records={key:compare(x)for key,x in grid0.items()}
    same=(S[:,:,:2].mean(2)*S[:,:,2:].mean(2)).mean((1,2))
    cross=(S[:,:,:2].mean(2)*S[:,::-1,2:].mean(2)).mean((1,2))
    den=(np.square(S[:,:,:2]).mean((1,2,3))+np.square(S[:,:,2:]).mean((1,2,3)))*.5
    cases=[];summary=[];info={}
    for tag,idx in [('all',np.ones(len(i),bool)),('bothTen',mask)]:
        if not idx.any():continue
        D,n=dist21(math0,pairs[idx],np.column_stack([same,cross,den])[idx])
        info[tag]=dict(**n,repeat=ci17(D[:,0]/D[:,2]),shared=ci17(D[:,1]/D[:,2]))
        for name,(assign,lookup,hits) in records.items():
            r=dict(scope=tag,method=name,**n)
            data=np.column_stack([assign.mean(1),lookup.mean(1),records['characters'][0].mean(1),records['characters'][1].mean(1),
                                  (assign==1).all(1),((hits[i]==1)&(hits[j]==1)).all(1)])
            vals,_=dist21(math0,pairs[idx],data[idx])
            for k,v in [('assign',vals[:,0]),('top',vals[:,1]),('vsChar',vals[:,0]-vals[:,2]),('topVsChar',vals[:,1]-vals[:,3])]:ci21(r,k,v)
            r.update(allAssign=int(data[idx,4].sum()),allTop=int(data[idx,5].sum()),speciesAll=int((hits==1).all(1).sum()))
            summary.append(r)
    for r,(u,v)in enumerate(pairs):
        for name,(assign,lookup,hits)in records.items():
            cases.append(dict(A=math0['a'][u]['taxon'],B=math0['a'][v]['taxon'],color=inv.HUES[y[u]],ten=bool(mask[r]),method=name,
                 assign=assign[r].mean(),lookup=lookup[r].mean(),allAssign=bool((assign[r]==1).all()),allTop=bool(((hits[u]==1)&(hits[v]==1)).all())))
    return dict(groups=info,limits='Selected by old behavior. Unsupervised centering within these 64 species for each source/target and frame. Retrieval and assignment only. No claim of local protection, editing, or causal accuracy.'),cases,summary
if __name__=='__main__':
    stage21(B21,neighbor21,'Conditional supplementary diagnostic on 64 additional species. Cross all 2 prior and 3 additional prompts in both naming directions. Primary answer hs27, lexical 2+3 gram control, fixed layers, center by unlabeled panel. Pair choice means full 2 by 2 assignment sign, ties half; single-name top uses 64 candidates, fractional ties. Report both always 1. Compare cross products relative to mean energy. Require >.10 gain lower positive over characters on both tasks before further work. No tuning.',[O21,G21,C21],['p4521_roster.py','p4521_capture.py','p4521_coverage.py','p4521_predict.py'])
