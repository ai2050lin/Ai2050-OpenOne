"""External one-to-one decoding diagnostic. The off-diagonal ordering is never supplied to the solver."""
from p4498_base import *
from scipy.optimize import linear_sum_assignment
import p4498_retrieval as ret
ROOT=BASE/'collisions';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='24f35e3348ac2e4c2fdfb2d29ff79f8157cf8d7a42c46ebc9ccc5bfb887acfac'
def prior():ret.prior();checkmod(ret,PAR)
def design():
    return plan98(__file__,'collisions','异名靠近同一物种还是只认到同属，外部一一配对能否排除冲突',
      '全体候选里如果错配主要是同属竞争导致，禁止多名同时指同一目标应减少错误，且部分恢复两位成员。',
      '用相同自然特征，按名称两侧独立排序，比较逐行、逐列与全局最大和指派，按真同属、跨属、同目标冲突和双成员恢复拆分。',
      'Post-observation diagnostic. Fixed 170 per side. Compare individual argmax vs global Hungarian '
      'max similarity over the full unordered inventory; no genus supplied. Alphabetize by noun, '
      'repeat on reversed rows for uniqueness. Avoid tied rows in individual credit. Report exact, '
      'either same-genus, unordered top two both true genus and unrestricted best output collisions. '
      'No disambiguation claim from forced assignment alone. Require both names both wordings point '
      'gain>=.05 lower>0 on each direction and >=.50 of genera both species assigned correctly '
      'on both forms. Primary productBoth, alternatives raw, unsigned, spelling and mean15. '
      'Post-hoc conditional family resampling 4000 seed4475 on fixed responses not new assignments. '
      'Include case 304/305. CPU 900s 72MiB.',
      dict(retrieval=PAR),['p4498_signed.py','p4498_retrieval.py'])
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=PAR))
def solve(M,left,right):
    # The order is entirely independent of the true IDs. No shortcuts through diagonal ties.
    u=np.argsort(left,kind='stable');v=np.argsort(right,kind='stable')
    def match(a,b):
        i,j=linear_sum_assignment(M[np.ix_(a,b)],maximize=True)
        result=np.empty(170,int);result[a[i]]=b[j]
        return result
    return match(u,v),match(u[::-1],v[::-1])
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    out=[];tab=[];z={};rows=names(q);old=lines(ret.D)
    log=cpu_log(D) if first else lambda *a:None
    ids=np.arange(170)
    for j,(key,K) in enumerate(ret.geometry(q)):
        if key not in ['productBoth','product','productAbsBoth','downBoth','hs15','hs15Both','spell','embed']:continue
        rep=z[key]={};gg=[];valid=True
        for i,fr in enumerate(FRAMES):
            left=ids*2+340*i;right=left+1
            names0=lambda a:[rows[k]['noun'].casefold() for k in a]
            M=K[np.ix_(left,right)]
            a,b0=solve(M,names0(left),names0(right))
            exact=(a==ids)&(a==b0)
            gg.append(exact.reshape(85,2).all(1));rep[fr]={}
            for typ,U,targ,src0,h in [('taxon',M,right,left,a),('common',M.T,left,right,np.argsort(a))]:
                ranked=np.argsort(-U,axis=1,kind='stable')
                best=ranked[:,0]
                unique=(U==U.max(1,keepdims=True)).sum(1)==1
                need(np.array_equal((best==ids)&unique,np.array([old[k][key]==1 for k in src0])),'individual')
                hit=(best==ids)&unique
                gen=(best//2==ids//2)&unique
                two=(ranked[:,:2]//2==ids[:,None]//2).all(1)&(U[ids,ranked[:,1]]>U[ids,ranked[:,2]])
                freq=np.bincount(best[unique],minlength=170)
                share=(freq[best]>1)&unique
                mate=(best[::2]==best[1::2])&unique[::2]&unique[1::2]
                gain=cluster(q,exact.astype(float)-hit)
                valid=bool(valid and gain[0]>=.05 and gain[1]>0 and np.array_equal(a,b0))
                rec=rep[fr][typ]=dict(top=int(hit.sum()),genus=int(gen.sum()),bothTop=int(two.sum()),
                  conflictingQueries=int(share.sum()),sameWinner=int(mate.sum()),tied=int((~unique).sum()),
                  assigned=int(exact.sum()),sensitive=int((a!=b0).sum()),gain=gain)
                out.append(dict(arm=key,frame=fr,direction=typ,**{k:v for k,v in rec.items() if k!='gain'},
                          delta=gain[0],low=gain[1],high=gain[2]))
                for n,r in enumerate(src0):
                    tab.append(dict(case=rows[r]['case_id'],method=key,noun=rows[r]['noun'],
                        nearest=rows[targ[best[n]]]['noun'],assigned=rows[targ[h[n]]]['noun'],
                        rank=old[r][key],hit=bool(hit[n]),genus=bool(gen[n]),both=bool(two[n]),
                        shared=bool(share[n]),pairConflict=bool(mate[n//2]),assignedRight=bool(exact[n])))
        rep['strict']=int(np.sum(gg[0]&gg[1]))
        rep['passes']=bool(valid and rep['strict']>=43)
        log(key,j+1,17)
    log('done',17,17)
    return z,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
