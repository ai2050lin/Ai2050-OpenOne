"""Contrast references from P4515 with common model geometry. Labels only score, never fit."""
from p4521_views import *
R21=ROOT21/'reference'
def reference21(q,log):
    m,z,f,p,h,tr,te=data21()
    bundle=np.load(V21/'local/panel.npz')
    X=bundle['x'];y=m['y'];score=winner15(z[f],q)
    Y=np.eye(11)[y];pairs=bundle['pairs'];i,j=pairs.T;dif=y[i]!=y[j]
    U=X[i]-X[j];direct=Y[i]-Y[j]
    # Orthogonal reference contrast on the differing-color subset only.
    dot=np.einsum('ijkd,id->ijk',U,direct)
    need(np.allclose(dot,bundle['orient']),'label alignment')
    projected=dot[...,None]*direct[:,None,None,:]/2
    H=parts21(projected);G=parts21(U-projected);full=parts21(U)
    need(np.max(abs(H+G-full))<1.e-9,'perpendicular')
    cases=[];summary=[]
    align=(dot>0).all((1,2));against=(dot<0).all((1,2))
    avg=dot.mean(-1);sci,vern=avg.T
    # Test whether the selected reference direction accounts for more shared product than
    # expected from drawing two other color labels with the same within-genus frequency pattern.
    def oriented(ids):
        d=dot[ids];u,v=avg[ids].T
        A=H[ids];B=full[ids]
        return np.column_stack([B[:,0],B[:,2],A[:,0],A[:,2],G[ids,2],(d>0).mean((1,2)),align[ids],against[ids],
             align[ids].astype(float)-against[ids],(u>0)&(v>0),(u<0)&(v<0),np.sign(u)*np.sign(v),d.mean((1,2)),(d==0).mean((1,2))])
    strict=bundle['strict']
    for tag,basis in [('all',dif),('bothStrict',dif&strict[i]&strict[j]),('noOverlap',dif&~(bundle['shared'][i]|bundle['shared'][j])),
                       ('withoutWhiteYellow',dif&(y[i]<9)&(y[j]<9))]:
        D,num=dist21(m,pairs[basis],oriented(basis));r=dict(scope=tag,**num)
        for key,x in [('energyShare',D[:,2]/D[:,0]),('crossAlong',D[:,3]/D[:,0]),('crossRest',D[:,4]/D[:,0]),
                ('coherenceAlong',D[:,3]/D[:,2]),('coherenceRest',D[:,4]/(D[:,0]-D[:,2])),
                *[(name,D[:,k+5])for k,name in enumerate(('right','allRight','allWrong','net','meanRight','meanWrong','coSign','margin','ties'))]]:
            ci21(r,key,x)
        r['allRightN']=int(align[basis].sum());r['allWrongN']=int(against[basis].sum())
        summary.append(r)
    log('project',1,3)
    # With labels permuted instead of names the number of differing pairs stays fixed in every genus.
    # Precompute lookup for all color contrasts and all ten actual prompts.
    rand=np.random.default_rng(4521);B=[];C=[]
    for _,g in bygen17(m,te):
        n=len(g)
        a,b=np.array(list(itertools.combinations(range(n),2))).T
        ids=y[g][np.vstack([np.arange(n),rand.random((4096,n)).argsort(1)])]
        u=ids[:,a];v=ids[:,b];idx=np.arange(len(a))
        sel=u!=v;count=sel.sum(1);need(count.min()>0 and np.ptp(count)==0,'mix')
        d=X[g[a]]-X[g[b]]
        # Precompute 121 small matrices per group then gather only the requisite element per shuffle.
        cs=np.zeros((len(a),11,11));sign=np.zeros_like(cs);joint=np.zeros_like(cs)
        for c in range(11):
            diff=d[:,:,:,c,None]-d
            science,common=diff.transpose(1,0,2,3)
            cs[:,c,:]=(science.sum(1)*common.sum(1)-(science*common).sum(1))/(20*22)
            sign[:,c,:]=(diff>0).mean((1,2));joint[:,c,:]=(diff>0).all((1,2)).astype(float)-(diff<0).all((1,2))
        vals=[(table[idx,u,v]*sel).sum(1)/count for table in [cs,sign,joint]]
        base=(np.square(d).mean((1,2,3))*sel).sum(1)/count
        B.append(np.stack(vals,1));C.append(base)
    A=np.mean(B,0);A[:,0]/=np.mean(C,0)
    tests={}
    for label,arr in zip(['crossAlong','right','net'],A.T):
        need(abs(summary[0][label]-arr[0])<1.e-8,'permutation')
        tests[label]=dict(actual=float(arr[0]),nullMean=float(arr[1:].mean()),interval=np.quantile(arr[1:],[.025,.975]).tolist(),
                 p=float((1+(arr[1:]>=arr[0]).sum())/len(arr)))
    log('label null',2,3)
    for k in np.flatnonzero(dif):
        u,v=i[k],j[k]
        cases.append(dict(family=m['a'][u]['family'],genus=m['a'][u]['genus'],A=m['a'][u]['taxon'],B=m['a'][v]['taxon'],
           refA=inv.HUES[y[u]],refB=inv.HUES[y[v]],strict=bool(strict[u]&strict[v]),group='aligned' if align[k] else 'opposite' if against[k] else 'mixed',
           sci=sci[k],common=vern[k],cross=full[k,2],along=H[k,2],rest=G[k,2],correctA=int((score[u]==y[u]).sum()),correctB=int((score[v]==y[v]).sum())))
    archive20(R21,perm=A,projected=H,rest=G)
    return dict(tests=tests,limits='References distinguish one relative direction per different-color pair. Orthogonal space can still carry other color signal. Null p-values unadjusted, reference labels may be imperfect. The 10 prompt margins are correlated.'),cases,summary
if __name__=='__main__':
    stage21(R21,reference21,'On differing known references, split raw cross-name product exactly into true label contrast (unit eA-eB) and orthogonal complement. Shuffle whole reference assignments within genus 4096 times preserving exact label histograms. Primary statistic equal genus mean across-frame/alias agreement with reference ordering, secondary signed ten-of-ten imbalance and shared product along label direction per total score energy. Use 0.05/3 one-sided tail for three outcomes. No inference from conditioned subsets or tie-breaking.',[V21],['p4521_views.py'])
