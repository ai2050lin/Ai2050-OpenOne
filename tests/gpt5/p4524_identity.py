"""Old 64: hold name, vary reader, preserve source/answer location and lexical controls."""
from p4524_base import *

def trial24(scores,owner):
    # queries x templates x candidates. Any near tie disqualifies the template.
    n=len(owner);x=scores[np.arange(n),:,owner];rival=scores.copy()
    rival[np.arange(n),:,owner]=-np.inf
    hi=rival.max(-1);rank=1+(rival>=x[:,:,None]-1.e-7).sum(-1)
    return (rank==1).all(1),rank.max(1),x.min(1),hi.max(1)

def confidence24(a,fam):
    if len(a)==0:return [None]*3
    w=draw14(fam)
    return ci17((w@np.asarray(a,dtype=float))/w.sum(1))

def identity24(q,log):
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,tok=prefix24(q)
    archive=np.load(AL23/'local/panel.npz');n=len(ids)
    names=[[items[j][k]for j in ids]for k in ('taxon','common')]
    token=[[seq24(qs[4*j+k])for j in ids]for k in range(2)]
    disjoint=np.array([not set(x)&set(y)for x,y in zip(*token)])
    last=np.array([x[-1]==y[-1]for x,y in zip(*token)])
    family=np.array([items[j]['family'] for j in ids]);idx=np.arange(n)
    methods=[{},{}];arrays={};summary=[];cases=[]
    for k,s in enumerate(SOURCES):
        M=methods[k]
        for key in ['name12','answer34']:
            M[key+'_fit']=archive[s+key][:,:,:,1-k].transpose(1,2,0)
        M['terminalID']=np.equal.outer([t[-1]for t in token[1-k]],[t[-1]for t in token[k]])[:,None,:].astype(float)
        M['chars']=binary24(list(map(grams24,names[1-k])),list(map(grams24,names[k])))[:,None,:]
        M['tokens']=binary24(token[1-k],token[k])[:,None,:]
    for stage,(label,l,pos)in enumerate([('static',0,0),('name12',12,0),('name34',34,0),('answer34',34,3)]):
        A=old_pos24(qs,l,pos);old=A[ids];background=A[lookup[tr]]
        H=po.combine15(rows,np.load(D21/f'hs{l}.npy'),np.load(RD/f'hs{l}.npy')).reshape(n,3,2,4,5120)
        new=B17(H[:,1:,:,pos]).astype(float)
        controls=B17(join16(m,l)[f[tr][:,:,[3,4]],pos]).transpose(0,2,1,3).astype(float)
        for k,s in enumerate(SOURCES):
            M=methods[k]
            X=unit23(old[:,:,k]-background[:,:,k].mean(0))
            Y=unit23(new[:,:,1-k]-controls[:,:,1-k].mean(0))
            M[label+'_cos']=Y@X.mean(1).T
            if label in ('name12','answer34'):
                Z=unit23(old[:,:,k]).reshape(n*2,-1)
                W,_=fit_address23(Z,np.repeat(np.eye(n),2,0))
                M[label+'_noBG']=unit23(new[:,:,1-k])@W.T
                # Remove the direction of the initial last-token embedding per row.
                if label=='name12':
                    v,w=static
                    def perp(h,u):
                        return h-(h*u).sum(-1,keepdims=True)*u
                    x0=perp(old[:,:,k],v[0][:,:,k]);x1=perp(background[:,:,k],v[1][:,:,k])
                    y0=perp(new[:,:,1-k],w[0][:,:,1-k]);y1=perp(controls[:,:,1-k],w[1][:,:,1-k])
                    M['orthogonal']=unit23(y0-y1.mean(0))@unit23(x0-x1.mean(0)).mean(1).T
        if label=='static':static=((unit23(old),unit23(background)),(unit23(new),unit23(controls)))
        log(label,stage+1,5)
    for k,s in enumerate(SOURCES):
        M=methods[k];measured={}
        for key,T in M.items():
            arrays[s+'_'+key]=T
            ok,rank,minimum,imp=trial24(T,idx)
            measured[key]=ok
            for i,j in enumerate(ids):
                cases.append(dict(fit=s,method=key,taxon=items[j]['taxon'],common=items[j]['common'],disjoint=bool(disjoint[i]),
                    sameLast=bool(last[i]),targetMin=minimum[i],maxOther=imp[i],worstRank=int(rank[i]),hit=bool(ok[i])))
        need(measured['name12_fit'].sum()==3,'P4523 replication')
        for label,mask in [('all',idx>=0),('none',disjoint),('overlap',~disjoint),('sameLast',last),('differentLast',~last)]:
            for key,ok in measured.items():
                diff=ok.astype(float)-measured['chars']
                v=confidence24(diff[mask],family[mask])
                summary.append(dict(fit=s,group=label,method=key,n=int(mask.sum()),hits=int(ok[mask].sum()),families=len(set(family[mask])),
                    gain=v[0],lo=v[1],hi=v[2]))
    archive20(I24,**arrays,ids=ids)
    log('same questions',5,5)
    return dict(n=n,sameLast=int(last.sum()),noShared=int(disjoint.sum()),
        limit='Already inspected 64. Different readers on same two PN prompts. noBG removes only the 163 background constraints. Cosine changes both centering and estimator. Orthogonal removes one direct vector, not all consequences of a terminal ID. Not a causal deletion.'),cases,summary
if __name__=='__main__':
    stage24(I24,identity24,'Old 64, hold other name and PN ordering. Compare P4523 dual constraints (one source name, 163 backgrounds), remove background rows, centered mean cosine, last hidden state with the raw embedding component removed, lexical controls. Freeze all methods; do not use any to choose a new primary predictor. Paired family resamples conditional on old probe bank.',[N24])
