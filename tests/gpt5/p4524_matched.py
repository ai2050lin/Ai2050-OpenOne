"""Old NP templates vs supplemental labels. Within-genus tests with same reference color."""
from p4524_joint import *
P24=R24/'matched'

def matched24(q,log):
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,tok=prefix24(q)
    y=np.array([v['gold']for v in items]);size=len(items)
    pairs=pairing21(dict(a=items),range(size))
    i,j=pairs.T;N=len(i)
    T=[[seq24(qs[4*r+s])for r in range(size)]for s in (0,1)]
    grams=[[grams24(v[k])for v in items]for k in ('taxon','common')]
    def nonshared(G):
        return np.array([not (set(G[0][a])|set(G[0][b]))&(set(G[1][a])|set(G[1][b]))for a,b in pairs])
    no=nonshared(T);same=y[i]==y[j]
    strict=np.array([v['strict']for v in items])
    w=winner15(po.load15(qs).reshape(size,2,2,16),q)
    stable=(w==y[:,None,None]).all((1,2))
    # Two opposite layouts, rows scientific and columns common. Track scores on all four edges.
    edge={}
    def four(M):
        return np.column_stack([M[i,i],M[j,j],M[i,j],M[j,i]])
    for k,strings in [('spelling',grams),('tokens',T)]:
        edge[k]=np.repeat(four(binary24(*strings))[:,None],2,axis=1)
    for h,(tag,l,pos) in enumerate([('name12',12,0),('name34',34,0),('answer34',34,3)]):
        X=old_pos24(qs,l,pos);X=unit23(X-X[lookup[tr]].mean(0))
        edge[tag]=np.stack([four(X[:,k,0]@X[:,1-k,1].T)for k in range(2)],1)
        log(tag,h+1,5)
    # Supplemental aliases are a distinct, paired scientific-name problem: use only one label per species.
    A=np.load(E24/'local/panel.npz');owner=A['owner'];where={k:u for u,k in enumerate(owner)}
    exists=np.array([a in where and b in where for a,b in pairs])
    alias={};r,s=pairs[exists].T;u=[where[t]for t in r];v=[where[t]for t in s]
    for label in ['name12','answer34','tokens','chars']:
        M=A[label]
        alias['spelling'if label=='chars'else label]=np.stack([M[u,:,r],M[v,:,s],M[u,:,s],M[v,:,r]],2)
    log('new names',4,5)
    # Strict paired recognition requires each score of the two correct edges to exceed both off-diagonal scores.
    def measure(G):
        out={}
        for k,M in G.items():
            right=M[:,:,:2].min(2);bad=M[:,:,2:].max(2)
            direct=(right>bad+1e-7).all(1)
            reversed0=(M[:,:,2:].min(2)>M[:,:,:2].max(2)+1e-7).all(1)
            delta=M[:,:,:2].sum(2)-M[:,:,2:].sum(2)
            score=np.where(np.abs(delta)<1.e-7,.5,.5+.5*np.sign(delta)).mean(1)
            out[k]=np.column_stack([direct,reversed0,score])
        return out
    W=measure(edge);A0=measure(alias)
    summary=[];cases=[]
    sameEnd=np.array([T[1][a][-1]==T[1][b][-1]for a,b in pairs])
    for origin,values,subset in [('old',W,np.ones(N,bool)),('new',A0,exists)]:
        tests={'same':same,'different':~same,'sameNoTokens':same&no,'sameStrict':same&strict[i]&strict[j],
            'sameAllCorrect':same&stable[i]&stable[j],'sameNoTokensAndCommonLast':same&no&sameEnd}
        if origin=='new':
            tests={'same':same,'different':~same,'sameAllOldCorrect':same&stable[i]&stable[j]}
        for key,mask in tests.items():
            sub=mask[subset];P=pairs[subset][sub]
            if not len(P):continue
            for k,stat in values.items():
                v=stat[sub];base=values['spelling'][sub]
                D,info=dist21(dict(a=items),P,np.column_stack([v,v-base]))
                row=dict(origin=origin,scope=key,model=k,**info,strictN=int(v[:,0].sum()),reverseN=int(v[:,1].sum()))
                for j0,t in enumerate(['strictRate','reverse','assignment','gain','reverseGain','assignmentGain']):ci21(row,t,D[:,j0])
                summary.append(row)
    for b0,(r0,s0)in enumerate(pairs):
        record=dict(a=items[r0]['taxon'],b=items[s0]['taxon'],family=items[r0]['family'],genus=items[r0]['genus'],same=bool(same[b0]),
                    disjoint=bool(no[b0]),sameCommonEnd=bool(sameEnd[b0]),oldAllRight=bool(stable[r0]and stable[s0]),bothNew=bool(exists[b0]))
        for k,v in W.items():record[k]=bool(v[b0,0])
        cases.append(record)
    archive20(P24,pairs=pairs,exists=exists,no=no,correct=stable,**edge,**{'alias_'+k:x for k,x in alias.items()})
    log('within genus',5,5)
    return dict(all=N,same=int(same.sum()),newPairs=int(exists.sum()),newDifferent=int((~same&exists).sum()),
        limit='Pair is given externally. This cannot measure global identification or editing. Reused mixed-color 616 are outside the 480 selection, so the new panel is unsuitable to claim within-genus different-color knowledge. Equal genera + family intervals conditional on centering. Disjoint excludes any overlap between both Latin names and both common names.'),cases,summary

if __name__=='__main__':
    stage24(P24,matched24,'Retrospective after no within-genus color variance on the new aliases. Compare two-by-two rank in the same genus and same flower color. Old name vs common, opposing forms. New synonym vs original dual-name gallery restricted to two target species when both have new names. Both correct similarities must exceed both wrong ones per layout. Also report reverse and signed sum comparison with half credit for ties. No reuse as blind.',[E24,J24],['p4524_joint.py','p4524_spill.py','p4524_extension.py','p4524_identity.py'])
