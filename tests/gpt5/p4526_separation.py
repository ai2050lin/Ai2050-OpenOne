"""Exploratory contrast. Do color-matched congeneric names remain pairable after filtering out shared tokens?"""
import p4524_base
from p4526_base import *
J26=R26/'separation'

def separate26(q,log):
    m,u,z,y,f,sub=data26(q)
    n=len(y);pairs=pairing21(m,range(n));i,j=pairs.T
    tok=[[set(seq24(u[4*k+r])) for k in range(n)] for r in (0,2)]
    chars=[[grams24(u[4*k+r]['noun'])for k in range(n)]for r in (0,2)]
    common=np.array([x['kind']=='common'for x in m['a']])
    held=np.isin(i,sub['held']);need(np.array_equal(held,np.isin(j,sub['held'])),'family split')
    independent=np.array([not (tok[0][a]|tok[0][b])&(tok[1][a]|tok[1][b])for a,b in pairs])
    clean=independent&common[i]&common[j]
    same=y[i]==y[j]
    right=np.load(V25/'local/panel.npz')['correct']
    suffix=np.array([seq24(u[4*a+2])[-1]==seq24(u[4*b+2])[-1]for a,b in pairs])
    masks=dict(dev=~held,devMatched=~held&same&clean,held=held,heldSame=held&same,matched=held&same&clean,
        matchedSameEnd=held&same&clean&suffix,matchedRight=held&same&clean&right[i]&right[j],different=held&~same&clean)
    def evaluate(M):
        # M[order, source, candidate]; 4 correct vs swapped edges. Pair assignment uses the two diagonal sum.
        a,b,c,d=M[:,i,i],M[:,j,j],M[:,i,j],M[:,j,i]
        D=(a+b)-(c+d)
        rate=np.where(abs(D)<=1.e-7,.5,(D>0).astype(float)).mean(0)
        strict=(np.minimum(a,b)>np.maximum(c,d)+1.e-7).all(0)
        pos=(D>1.e-7).all(0);neg=(D< -1.e-7).all(0)
        return np.column_stack([rate,strict,pos,neg,D.mean(0)])
    def crossed(X):
        return evaluate(np.stack([X[:,0,r]@X[:,1,1-r].T for r in (0,1)]))
    score={label:evaluate(binary24(*sets)[None])for label,sets in [('char',chars),('token',tok)]}
    score['logit']=crossed(unit23(z))
    score['logitRaw']=crossed(z)
    # Generate every layer without reusing the assignment labels in the geometry.
    for l in range(41):
        H=np.load(D25/f'hs{l}.npy',mmap_mode='r')
        for pos,name in [(0,'name'),(3,'answer')]:
            x=B17(H[:,pos]).reshape(n,2,2,-1).astype(float)
            score[name+str(l)]=crossed(unit23(x))
        if l%5==0:log('hs'+str(l),l+1,44)
    methods=list(score);B=np.stack(list(score.values()),1)
    # Select the two sites separately on development only. All developmental pairs to avoid optimizing tiny groups.
    agg,stats=draws26(m,pairs[~held])
    train=agg(B[~held,:,0])[0]
    chosen={name:max([name+str(l)for l in range(41)],key=lambda k:train[methods.index(k)])for name in ['name','answer']}
    log('fixed selection',42,44)
    rows=[];cases=[];support={}
    for tag,mask in masks.items():
        if not mask.any():continue
        agg,counts=draws26(m,pairs[mask])
        support[tag]=counts
        V=agg(B[mask].reshape(mask.sum(),-1)).reshape(4001,len(methods),5)
        for k,method in enumerate(methods):
            row=dict(scope=tag,model=method,**counts,chosen=method in chosen.values(),positive=int(B[mask,k,2].sum()),
                negative=int(B[mask,k,3].sum()),strict=int(B[mask,k,1].sum()))
            for field,d in [('rate',V[:,k,0]),('gain',V[:,k,0]-V[:,0,0]),('strictRate',V[:,k,1]),('margin',V[:,k,4])]:ci21(row,field,d)
            rows.append(row)
    for p,(a,b)in enumerate(pairs):
        if not masks['matched'][p]:continue
        x=m['a'][a];t=m['a'][b]
        v=dict(A=x['taxon'],B=t['taxon'],aliasA=x['alias'],aliasB=t['alias'],family=x['family'],genus=x['genus'],
            color=x['color'],bothRight=bool(right[a] and right[b]),commonSameEnd=bool(suffix[p]))
        for name in ['char','logit',chosen['name'],chosen['answer'],'answer27','answer34','answer40']:
            v[name]=score[name][p,0];v[name+'_strict']=bool(score[name][p,1])
        cases.append(v)
    archive20(J26,pairs=pairs,table=B,**masks)
    log('contrasts',44,44)
    return dict(selected=chosen,methods=methods,counts=support,
      limit='Post hoc and roster supplied. Normalized raw vectors. Pair sums and separately a stricter four-edge test. Score = average across opposite orders, tie half. Held same color is by reference, not necessarily correct. Matched excludes all shared cross-register token IDs for either plant and requires two common names. No global address, causality or independent blind claim.'),cases,rows

if __name__=='__main__':
    stage26(J26,separate26,'Post hoc diagnostic after failure of crossed output prediction. Test the necessary distinction of congeneric species with the same reference flower color. No shared tokens across the two Latin and two English names in matched set. Use all 41 saved layers, normalized raw vectors, no learned projection. Choose layer per site by equal-genus pairing success on 155 development species only, ties earliest. Compare held to char and token, same common ending control, and actual color score vectors. Tie tolerance 1e-7, mean per genus, 4000 family draws, small strata descriptive. Never select on held rank or infer edit feasibility.',[P26,F26])
