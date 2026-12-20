"""Same-host audit. Remove all inaccessible inputs and recalculate the predictions."""
import p4524_base
from p4533_identity import *
from p4533_restricted import U33
from p4533_layers import vectors33
def audit33():
    print(parent.now(),'prior',flush=True)
    q=prior33();roots=[M33,A33,F33,E33,S33,D33,L33,C33,U33,H33]
    stages={root.name:check33(root)for root in roots}
    for root in roots:
        p=read(root/'offline_plan.json')
        need(p['snapshot']==q['snapshot']and p['design']==q['design'] and
            all(stages[k]==v for k,v in p['inputs'].items()),'lineage')
    m=panel28(M33);s=panel28(A33);F=panel28(F33);E=panel28(E33)
    ids,b=panels33(m,'evaluation');u=m['u'];bg=m['bg']
    sides=panels33(m,'development')
    need(not set(np.r_[ids,b])&set(np.concatenate(sides)),'split')
    sim,weights,words=arrays33();errors=[]
    # Restrict tensor rows to two visible supports, columns to the support set and visible backgrounds.
    class Restricted:
        def __init__(self,x,allowed):self.x=x;self.allowed=allowed
        def __getitem__(self,sel):
            role,subject,order,col=sel
            need(role!=k and np.isin(subject,ids).all()and self.allowed[col].all(),'hidden state access')
            return self.x[sel]
    for h in range(6):
        k,v=divmod(h,2);known=np.zeros(8208,bool)
        known[u[np.arange(3)!=k][:,ids]]=True;known[bg[v,b-164]]=True
        need(known.sum()==2300 and not known[u[k,ids]].any()and not known[bg[1-v,b-164]].any(),'roles')
        x,y,L=make33(ids,b,k,v,m,{key:Restricted(z,known)for key,z in sim.items()},weights,
            [w if a else None for w,a in zip(words,known)])
        design=np.stack(list(x.values()),-1);Y=np.stack(list(y.values()),-1)
        for name,mask in masks33(list(x)).items():
            beta=F[name+'ridge'+str(h)]
            val=design[:,:,mask]@F[name+'w'+str(v)]
            yhat=Y[:,masks33(list(y))[name]]@beta[1:]+beta[0]
            errors.extend([float(abs(yhat-F[name+'Positive'][h]).max()),float(abs(val-F[name][h]).max())])
        for name,prob in L.items():errors.append(float(abs(prob-F[name][h]).max()))
    need(max(errors)<1e-9,'predict')
    print(parent.now(),'inputs',len(errors),max(errors),flush=True)
    native=panel28(F32)['native'];counts=[];M=F['mixed'];t=E['evaluationTruth']
    base=F['native'];sm=E['evaluationSame']
    for h in range(6):
        k,v=divmod(h,2)
        panel=native[k][np.ix_(ids,bg[1-v,b-164].ravel())]
        R=np.exp(panel);R=R/(1+R.sum(0));Y=R.reshape(len(ids),len(b),2).max(2)
        need(np.max(abs(np.log(Y)-t[h]))<1e-10,'competitor')
        y=Y.argmax(1);x=M[h].argmax(1)
        counts.append([int((y==x).sum()),int((y==base[h].argmax(1)).sum())])
    need(np.sum(counts,axis=0).tolist()==[63,52],'counts')
    D=panel28(D33);Z=panel28(U33);gen=m['gen'][b];clean=D['clean']
    docs=docs31()
    def tok(j):return set(docs[j]['ids'][docs[j]['start']:docs[j]['pos'][0]+1])
    for k0,R in enumerate([D,Z]):
        P=R['assignment'];ix=np.arange(len(b))
        need(np.all(np.sort(P,axis=1)==ix),'assignment')
        codes=np.unique(gen,return_inverse=True)[1]
        need((codes[P]==codes).all(),'genus')
        if k0==1:
            need(np.all(P[:,~clean]==ix[~clean]),'frozen')
            for j0 in ix[clean]:
                for j in np.unique(P[:,j0]):
                    need(not tok(bg[0,b[j0]-164,0])&tok(bg[1,b[j]-164,0]),'edge')
        pred=M.argmax(2);truth=t.argmax(2);valid=clean[truth]if k0 else np.ones_like(truth,bool)
        totals=np.zeros(len(P),int)
        # In taxon coordinates. No inverse indexing for the alias direction.
        for h in range(6):
            a0,b0=(pred[h],truth[h]) if h%2==0 else (truth[h],pred[h])
            totals+=((P[:,a0]==b0)&valid[h]).sum(1)
        need(np.array_equal(totals,R['allmixed']),'draws')
    # Independent evaluation of development-selected layer for the held gallery.
    tables=readcsv16(L33)
    select=max((x for x in tables if x['side']=='development'and x['scope']=='all'),key=lambda x:int(x['hit']))
    need(select['position']=='last' and select['layer']=='28','selection')
    z=B17(fetch30(m['origin'],28,3)).astype(float)
    z/=np.linalg.norm(z,axis=1,keepdims=True)
    Z=z[::2]+z[1::2];Z/=np.linalg.norm(Z,axis=1,keepdims=True)
    sel=[]
    for h in range(6):
        k,v=divmod(h,2)
        A=Z[u[np.arange(3)!=k][:,ids,0]//2].mean(0)
        B=Z[bg[v,b-164,0]//2]
        sel.append(int(((A@B.T).argmax(1)==truth[h]).sum()))
    need(sum(sel)==48,'first')
    C=panel28(H33);_,p=samples29();v0=p['obs'][ids,:,:,:11].astype(float);g=p['gold'][ids]
    v0-=v0.mean(3,keepdims=True)
    ix=C['ix'];errs=[]
    for draw in [0,1,2,888,8192]:
        J=C['assignment'][draw]
        Y=v0[J,np.arange(3)]
        for k in range(3):
            A=Y[:,k];P0=np.delete(Y,k,axis=1).mean(1)
            A1=gap33(A,g);P1=gap33(P0,g);marg=[];vec=[]
            for i in ix:
                peers=(g==g[i])&(m['gen'][ids]==m['gen'][ids[i]])
                peers[i]=False
                marg.append(np.mean(abs(A1[i]-P1[peers]))-abs(A1[i]-P1[i]))
                vec.append(np.mean(abs(A[i]-P0[peers]))-np.mean(abs(A[i]-P0[i])))
            errs.extend([abs(np.mean(marg)-C['gapSum'][draw,k]),abs(np.mean(vec)-C['vecSum'][draw,k])])
    need(max(errs)<1e-8,'profile')
    info=dict(phase=4533,scope=MODE15,parent=HASH33,receipt=None,snapshot=q['snapshot']['model_snapshot'],
      stages=stages,code={x.name:file_sha(x)for x in sorted(HERE.glob('p4533_*.py'))},
      checks=dict(restrictedInputs=len(errors),maxError=max(errors),mixedNative=counts,drawsChecked=16386,
          selected=select,byFold=sel,donorError=float(max(errs))),
      limit='CPU local only. Scores from exposed family partition. No weight edits, new inference, independent replication or intervention.')
    path=R33/'audit.json';emit28(path,info)
    print(parent.now(),file_sha(path),info['checks'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit33()
