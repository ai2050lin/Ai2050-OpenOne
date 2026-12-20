"""Post-hoc: how far can removing additive popularity effects help individual lookup?"""
import p4524_base
from p4527_identity import *
from scipy.optimize import linear_sum_assignment
O27=R27/'competition'
def compete27(q,log):
    m=bundle27('fresh');n=len(m['a'])
    coef=np.load(M27/'local/panel.npz')['coeff']
    orig=np.load(I27/'local/panel.npz')
    tags=['chars','lexical','hidden','combined','answer34']
    idx=[METHODS27.index(k)for k in tags]
    matrices=np.zeros((len(tags),2,n,n))
    for f,(name,S)in enumerate(matrices27(m)):
        for j,a in enumerate(idx):matrices[j]+=coef[a,f]*S
    log('edges',1,6)
    reports={};cases=[];rows=[];panel={};ii=np.arange(n)
    for h,(name,A)in enumerate(zip(tags,matrices)):
        # If BOTH vertices had diagonal top in one direction, D would be strictly positive in both orders.
        d=A.diagonal(axis1=1,axis2=2)
        margin=d[:,:,None]+d[:,None,:]-A-A.transpose(0,2,1)
        conflict=(margin<=0).any(0);np.fill_diagonal(conflict,False)
        # Deterministic partition into cliques of mutually inconsistent diagonal targets.
        groups=[];order=np.argsort(-conflict.sum(1),kind='stable')
        for j in order:
            for members in groups:
                if all(conflict[j,t]for t in members):members.append(int(j));break
            else:groups.append([int(j)])
        part=np.zeros(n,int)
        for i,g in enumerate(groups):part[g]=i
        panel[name+'_part']=part;panel[name+'_raw']=A
        panel[name+'_margin']=margin.min(0)
        center=A-A.mean(2,keepdims=True)-A.mean(1,keepdims=True)+A.mean((1,2),keepdims=True)
        density=adjust25(A)
        metrics={}
        for op,M in [('raw',A),('mean',center),('density',density)]:
            rank=np.stack([rank27(v)for v in M])
            if op=='raw':need(np.array_equal(rank,orig['fresh_ranks'][idx[h]]),'rank')
            b=M.diagonal(axis1=1,axis2=2)
            need(abs(margin-(b[:,:,None]+b[:,None,:]-M-M.transpose(0,2,1))).max()<1.e-10,'bias invariance')
            joint=(rank==1).all((0,2))
            first=M.argmax(2)
            peaks=[int(np.bincount(v,minlength=n).max()) for v in (*first,*M.argmax(1))]
            panel[name+'_'+op+'_rank']=rank
            metrics[op]=int(joint.sum())
            rows.append(dict(model=name,method=op,n=n,globalAll=int(joint.sum()),globalOne=int((rank==1).sum()),
                medianWorst=float(np.median(rank.max((0,2)))),largestAttraction=max(peaks),upper=len(groups)))
        assign=[];unique=[]
        for M in A:
            row,col=linear_sum_assignment(M,maximize=True)
            need(np.array_equal(row,ii),'row')
            assign.append(col)
            unique.append(len(np.unique(M,axis=0))==len(M)and len(np.unique(M,axis=1))==len(M))
        assign=np.array(assign)
        panel[name+'_assignment']=assign
        badgen=np.array([group16(m,i)!=group16(m,j)for i,j in enumerate(assign[0])])
        metrics.update(globalAssignment=int((assign==ii).all(0).sum()),assignedDifferentGenus=int(badgen.sum()),
            uniqueVectors=bool(all(unique)),conflictingPairs=int(conflict.sum()//2),
            upper=len(groups),maxClique=max(map(len,groups)),touched=int(conflict.any(1).sum()))
        for i,r in enumerate(m['a']):
            cases.append(dict(model=name,plant=r['taxon'],alias=r['alias'],group=part[i],conflicts=int(conflict[i].sum()),
                assignedNP=m['a'][assign[0,i]]['alias'],assignedPN=m['a'][assign[1,i]]['alias'],
                **{op:int(panel[name+'_'+op+'_rank'][:,i].max())for op in ('raw','mean','density')}))
        reports[name]=metrics
        log(name,h+2,6)
    archive20(O27,**panel)
    return dict(report=reports,limit='Post hoc on mismatched pairing and global retrieval. Centering and top10 density use full unlabeled roster. Additive row/column corrections preserve pair margins. Partition upper bound is constructive, not tight. Global assignment diagnostics use a known complete bijective roster. Ties can be broken by index, assignments never constitute evidence of accuracy.'),cases,rows
if __name__=='__main__':
    stage27(O27,compete27,'Post hoc after pair gain and global loss. Reuse raw frozen scores. Compare full unlabeled two-way centering, fixed P4525 top-10 correction, and a complete one-to-one assignment diagnostic. No refit. Any nonpositive 2-cycle in either order precludes two unique global hits under any additive row and column terms. Certify an upper bound by partition into conflict cliques. Only original unique top metric for gate.',[M27,I27,G27],['p4527_mechanism.py','p4527_capture.py','p4527_identity.py','p4525_identity.py'])
