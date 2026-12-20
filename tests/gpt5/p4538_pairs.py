"""Predefined, answer-free hue search in each register. All prompts historical, no forward passes."""
import p4524_base
from p4538_base import *
EPS38=1e-7
def top38(A):
    m=A.max(-1,keepdims=True)
    return np.where(((m-A)<=EPS38).sum(-1)==1,A.argmax(-1),-1)
def pred38(X,Y):
    Z=X-Y
    return np.stack([top38(Z),top38(-Z)],-1)
def fields38():
    E=panel28(E34)
    return dict(contrast=E['Y'],spelling=panel28(F34)['lexFit'],residual=E['R'])
def trials38():
    m=panel28(M34);mask=m['scope_primary']
    a=m['pair'][mask];i,j=a.T;gen=m['gen'];g,one,gi=np.unique(gen[i],return_index=True,return_inverse=True)
    fam=m['family'][i[one]];y=m['gold'][a]
    need(len(i)==4308 and len(g)==107 and not m['dev'][a].any()and (gen[i]==gen[j]).all()and (y[:,0]!=y[:,1]).all(),'panel')
    return m,a,y,g,gi,fam
def weighted38(gi,f):
    W=draw14(f);W/=W.sum(1,keepdims=True)
    def agg(V):
        x=V.reshape(len(gi),-1)
        return (np.stack([np.bincount(gi,weights=column)for column in x.T],1)/np.bincount(gi)[:,None]).reshape(len(f),*V.shape[1:])
    return agg,W
def summarize38(row,k,boot):
    ci21(row,k,boot);row[k+'Mde']=float(2.8*boot[1:].std(ddof=1))
def pair38(q,log):
    m,a,y,g,gi,f=trials38();i,j=a.T;fields=fields38();Y=fields['contrast'];origin=panel28(E34)['top']
    pred={k:pred38(V[i],V[j])for k,V in fields.items()}
    pred['groupWinner']=np.stack([top38(Y[i]),top38(Y[j])],-1)
    pred['original']=np.stack([origin[i],origin[j]],-1)
    need(np.array_equal(pred['contrast'],pred38(Y[j],Y[i])[...,::-1]),'equivariant')
    # All color-wise additive components common to both plants cancel identically.
    bias=Y[m['dev']].mean(0)
    need(np.array_equal(pred['contrast'],pred38(Y[i]+bias,Y[j]+bias)),'common')
    k=np.arange(len(a));V=Y[i]-Y[j];known=(V[k,:,:,y[:,0]]-V[k,:,:,y[:,1]])>EPS38
    need(known.all((1,2)).sum()==1018,'oracle')
    # Store blind forecast before scoring. Oracle is not a competing estimator.
    cases=[];rows=[];panel=dict(pair=a,gold=y,known=known,**pred)
    scopes=dict(all=np.ones(len(i),bool),strong=m['scope_strong'][m['scope_primary']],noWY=(y<9).all(1),strict=m['scope_strict'][m['scope_primary']])
    for h,(scope,mask) in enumerate(scopes.items()):
        sub=np.where(mask)[0];ids,index=np.unique(gi[mask],return_inverse=True)
        agg,W=weighted38(index,f[ids]);allscore={}
        for key,P in pred.items():
            U=P[sub];truth=y[sub,None,None,:];hit=U==truth
            exact=hit.all(-1);one=hit.any(-1);rev=(U==truth[...,::-1]).all(-1)
            same=((U[...,0]==U[...,1])&(U[...,0]>=0));missing=(U<0).any(-1)
            for name,views in [('taxon',[0]),('alias',[1]),('both',[0,1])]:
                def joint(A):return A[:,views].all((1,2))
                paired=joint(exact)
                stats=dict(success=paired,knownSign=joint(known[sub]),reversed=joint(rev),unordered=joint(exact|rev),
                    same=same[:,views].mean((1,2)),missing=missing[:,views].mean((1,2)),cell=exact[:,views].mean((1,2)),
                    anyCorrect=one[:,views].mean((1,2)),perPlant=hit[:,views].mean((1,2,3)))
                per=agg(np.stack(list(stats.values()),1));z=W@per
                row=dict(scope=scope,view=name,method=key,n=len(sub),genera=len(ids),families=len(set(f[ids])),
                    hits=int(paired.sum()),hitGenera=len(np.unique(index[paired])),hitSpecies=len(np.unique(a[sub][paired])))
                for t,k1 in enumerate(stats):ci21(row,k1,z[:,t])
                rows.append(row);allscore[name,key]=z[:,0]
                if scope=='all':
                    for t,u in enumerate(ids):
                        cases.append(dict(view=name,method=key,genus=g[u],family=f[u],**dict(zip(stats,per[t]))))
        for row in rows:
            if row['scope']!=scope:continue
            for k1 in ['groupWinner','spelling','original']:
                summarize38(row,'gain_'+k1,allscore[row['view'],row['method']]-allscore[row['view'],k1])
        log(scope,h+1,len(scopes))
    archive20(P38,**panel)
    return dict(plan=SPEC38['pair'],methods=list(pred),scopes=list(scopes),source=check34(E34),
        note='P(i)=argmax(Y_i-Y_j), P(j)=argmin(Y_i-Y_j). No true hues used. knownSign only asks about the supplied correct axis, repeated on rows for comparison. Both names and orders must be correct for both. Other columns marked cell, perPlant, same, missing and anyCorrect are averages of individual cells.'),cases,rows
if __name__=='__main__':stage38(P38,pair38,SPEC38['pair'],[S38],['p4534_prediction.py','p4534_behavior.py','p4534_pairs.py'])
