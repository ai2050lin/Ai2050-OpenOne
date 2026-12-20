"""Predict model-native between-species color contrasts, separately from factual reference agreement."""
from p4520_mapping_fixed import *
def contrast20(m,te):
    pairs=np.array([(a,b)for k,g in bygen17(m,te)for a,b in itertools.combinations(g,2)])
    pos={j:i for i,j in enumerate(te)}
    i,j=np.vectorize(pos.__getitem__)(pairs).T
    return pairs,i,j
def domains20(m,te):
    p,i,j=contrast20(m,te);y=m['y'][te]
    match=y[i]==y[j]
    out={}
    for scope,mask in [('all',np.ones(len(i),bool)),('same',match),('different',~match)]:
        groups=defaultdict(list)
        for k in np.flatnonzero(mask):groups[group16(m,p[k,0])].append(k)
        W=np.zeros((len(groups),len(i)))
        for r,ix in enumerate(groups.values()):W[r,ix]=1/len(ix)
        fam=[k[0]for k in groups]
        out[scope]=(W,draw14(fam),len(set(fam)),int(mask.sum()))
    return i,j,y,out
def color20(q,log):
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    color=zero16(z[f[:,:,[1,4]],:11].astype(float))
    i,j,y,scope=domains20(m,te)
    seed=peer20(m,tr)
    group=bygen17(m,tr)
    F=np.load(F20/'local/panel.npz')
    features=['hs0','hs5','hs12','hs20','hs27','hs29','embedding','nativeV','otherV','randomV','V12','V20','finalV','context','att','mlp','query27']
    rows=[];examples=[];arrays={}
    for a,source in enumerate(['science','common']):
        for t,target in enumerate(['science','common']):
            pred={};G=color[te,t,::-1];base=color[tr,t,::-1]
            for name in features:
                x=F[name][h[:,a]].astype(float)
                v=[];bad=[]
                for d in [0,1]:
                    c=x[tr,d].mean(0);X=unit20(x[tr,d]-c);U=unit20(x[te,d]-c)
                    y0=base[:,d]
                    # Center the training rows within each discovery genus only.
                    xx=X.copy();yy=y0.copy()
                    offsets=np.zeros(len(tr))
                    for _,members in group:
                        ids=[tr.index(l)for l in members]
                        xx[ids]-=X[ids].mean(0);yy[ids]-=y0[ids].mean(0)
                        offsets[ids]=1/np.sqrt(len(ids))
                    xx*=offsets[:,None];yy*=offsets[:,None]
                    R=(U@xx.T)@np.linalg.solve(xx@xx.T+np.eye(len(tr)),np.column_stack([yy,yy[seed]]))
                    v.append(R[:,:11]);bad.append(R[:,11:])
                pred[name]=np.stack(v,1)
                if name in ['hs29','nativeV','query27']:pred[name+'Wrong']=np.stack(bad,1)
            pred['actualSource']=color[te,a]
            names=list(pred)
            T=G[i]-G[j];Y=np.stack([v[i]-v[j]for v in pred.values()],-1)
            mse=np.square(T[...,None]-Y).mean((1,2))
            sst=np.square(T).mean((1,2))
            r=np.arange(len(i))
            oriented=.5+.5*np.sign(Y[r,:,y[i]]-Y[r,:,y[j]]).mean(1)
            model=.5+.5*np.sign(T[r,:,y[i]]-T[r,:,y[j]]).mean(1)
            for label,(W,draw,nf,num)in scope.items():
                R=1-(draw@(W@mse))/(draw@(W@sst[:,None]))
                ori=(draw@(W@oriented))/draw.sum(1)[:,None]
                for k0,tag in enumerate(names):
                    row=dict(source=source,target=target,scope=label,method=tag,pairs=num,genera=len(W),families=nf)
                    for key,arr in [('R',R[:,k0]),('vsEmbed',R[:,k0]-R[:,names.index('embedding')]),
                          ('vsWrong',R[:,k0]-R[:,names.index('hs29Wrong')]),('vsV',R[:,k0]-R[:,names.index('nativeV')])]:
                        row[key],row[key+'Lo'],row[key+'Hi']=ci17(arr)
                    row.update(orientation=ori[0,k0]if label=='different'else '',actualOrientation=float((W@model).mean())if label=='different'else '')
                    rows.append(row)
            for tag in ['hs29','nativeV','hs29Wrong','query27']:arrays[source+'_'+target+'_'+tag]=pred[tag]
            examples.append(dict(source=source,target=target,rows=len(te),pairs=len(i)))
            log(source+target,a*2+t+1,4)
    archive20(C20,**arrays)
    return dict(method='Unit feature norm after centering by discovery register and layout. Equal genus centered training moments, ridge one, direct held-out loss. No evaluation refit. Group logits are not accuracy; orientation is pairwise only. Source output is a comparison, not an input.'),rows,examples
if __name__=='__main__':
    stage20(C20,color20,dict(common=SPEC20,predict='Direct 11-score forecast from discovery-only ridge in each name direction and opposite layout. Train within genus, equal genera; at test predict per species, difference only after ranking. Same/different official references secondary. Orientation compares score(A)-score(B) on reference(A) vs reference(B) using two labels for evaluation only. Static, rotated wrong-target, and previous controls.'),[F20],['p4520_mapping_fixed.py','p4520_features.py','p4520_account.py'])
