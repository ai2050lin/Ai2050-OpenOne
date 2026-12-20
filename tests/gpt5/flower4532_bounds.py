"""P4532 supplement: per-target and per-rotation ordering ceilings, reciprocal errors."""
import p4524_base
from p4532_transfer import *
V32=R32/'ceilings'
PARENT32='dcfb28d216fe2347bf7f27a7551176ee2d86faafb003cb873a6676523de0bc72'
def bounds32(q,log):
    need(file_sha(R32/'audit.json')==PARENT32,'main')
    m=panel28(M32);u=idx32();r,z=samples29();F=panel28(F32);P=panel28(P32)
    ids,cols=sides31(m)['evaluation'];n=len(ids);I=np.arange(n)
    same=np.array([[(r[i]['family'],r[i]['genus'])==(r[j]['family'],r[j]['genus'])and i!=j
                  and z['gold'][i]==z['gold'][j]for j in ids]for i in ids])
    need(same.sum()==82,'same')
    rows=[];cases=[];pan={}
    for ix,key in enumerate(METHODS32):
        raw=F[key]
        for op in ('competition','independent'):
            labs=[];rival=[];background=[];edges=[];colmax=[];ref=[];errs=[]
            for k in range(3):
                col=fold32(m,ids,cols,k)
                L=raw[k][np.ix_(ids,col)];o=m['owner'][col]
                M=probabilities31(L)[int(op=='competition')]
                within=np.stack([M[:,o==i].max(1)for i in ids],axis=1)
                np.fill_diagonal(within,-np.inf)
                lo=np.array([M[t,o==i].min()for t,i in enumerate(ids)])
                hi=M[:,o<0].max(1)
                other=within.max(1)
                wrong=within>=lo[:,None]-1e-7
                allmax=np.maximum(other,hi)
                worst=np.where(ids[:,None]==o[None,:],-np.inf,M).argmax(1)
                need(np.array_equal(M[I,worst],allmax),'max')
                if op=='competition':
                    panel=P['evaluation_'+key]
                    need(np.array_equal(lo,panel[0,k])and np.array_equal(allmax,panel[1,k]),'prior')
                labs.append(lo);rival.append(other);background.append(hi);colmax.append(col[worst])
                edges.append(wrong);ref.append(within>.10);errs.append(within)
            a,b,c=map(np.stack,(labs,rival,background));d=np.maximum(b,c)
            risk=np.stack(edges).any(0);alerts=np.stack(ref).any(0)
            # Thresholds may vary even per species. All are post-hoc ceilings.
            vsPeer=(a>b+1e-7).all(0);vsBack=(a>c+1e-7).all(0)
            free=(a>d+1e-7).all(0);globalOrder=a.min(0)>d.max(0)+1e-7
            exact=(a>d).all(0)
            need(np.array_equal(free,vsPeer&vsBack)and not np.any(globalOrder&~free),'relax')
            def both(mat):return int(np.triu(mat&mat.T&same,1).sum())
            rows.append(dict(method=key,op=op,n=n,peer=int(vsPeer.sum()),background=int(vsBack.sum()),
                jointFree=int(free.sum()),strictlyPositive=int(exact.sum()),jointGlobal=int(globalOrder.sum()),
                sixFree=int((free&m['six'][ids]).sum()),bothFail=int((~vsPeer&~vsBack).sum()),
                sameRank=int((risk&same).sum()),bothRank=both(risk),sameAlert=int((alerts&same).sum()),bothAlert=both(alerts)))
            for t,g in enumerate(ids):
                k=(a-d)[:,t].argmin()
                cases.append(dict(method=key,op=op,code=r[g]['code'],peer=bool(vsPeer[t]),background=bool(vsBack[t]),
                       free=bool(free[t]),globalOrder=bool(globalOrder[t]),worst=ROLE32[k],rival=int(colmax[k][t]),
                       own=a[k,t],maxPeer=b[k,t],maxBackground=c[k,t],margin=a[k,t]-d[k,t]))
            pan[key+'_'+op]=np.stack([a,b,c,colmax])
            pan[key+'_'+op+'_rival']=np.stack(errs)
        log(key,ix+1,len(METHODS32))
    archive20(V32,**pan)
    return dict(parentAudit=PARENT32,limit='Evaluation only. For each species and each omitted role separately allow arbitrary thresholds after seeing labels. Both positive orders and extra histories mandatory. Fixed candidate pool even in peer-only/background-only comparisons. Strictly positive additionally ignores numerical margin. An alert >.10 is not an edit. Reciprocal requires both directions across any omitted roles, not necessarily same role.'),cases,rows
if __name__=='__main__':
    stage32(V32,bounds32,'Post hoc after '+PARENT32+'. Hold 75-candidate competition fixed. Separate rival subjects vs background. Compare fixed order, arbitrary per-species per-rotation threshold order (>1e-7) and exact sign, also no competition. Reciprocal same-color alerts and rank conflicts. Only ceilings. No changes to fit.',[M32,F32,P32],['p4532_transfer.py','p4532_audit.py'])
    result=dict(parent=PARENT32,stage=check32(V32),code=file_sha(Path(__file__)),receipt=None)
    path=R32/'supplement.json';emit28(path,result)
    print(parent.now(),file_sha(path),flush=True)
