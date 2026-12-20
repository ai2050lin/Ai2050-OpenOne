"""Alias versus sibling causal preference for a fixed receiver. Diagnostic only."""
from p4491_base import *
import p4491_factor as factor,p4491_joint as joint
ROOT=BASE/'transfer';D=ROOT/'local';PF=ROOT/'preflight.json'
PLAN='b499e872e8a15c12a791079c3abd982430700bcba4f4d1a2c4b4677957b8f697'
def prior():
    prior91();checkmod(joint,factor.PAR);b.prior(factor)
    need(read(factor.PF)['plan_sha256']==PLAN,'factor plan')
def design():
    return plan91(__file__,'transfer','同物异名和同属近邻，哪个方向更能重现目标的干预效应',
     '接收题的实际读入方向能预测两种候选对颜色的相对影响，且比物名表示和词形更准确。',
     '在同一接收题固定上下文，异名和近邻各自配平两个头的幅度。比较出投影方向与颜色误差的排序。',
     'Post hoc, same exposed materials. Recipient natural V effect approximated by equal head-norm '
     'directions from true alias and wrong sibling alias. Primary binary preference: which donor yields '
     'smaller 11-score squared error, compare to smaller summed squared distance after O per head using '
     'actual query D, versus prepart mean V cosine, spelling, dev-profile D, selected signed D. '
     'Zero-gap or label ties half. Require >=.60 accuracy and >=.05 gain lower>0 over all simpler controls '
     'and always true, both frames and native and tail32, bootstrap family 4000 seed4475 fixed donors. '
     'Also true wins, agreement across precisions and frames, 30/20/42 subsets, effect R normalized to '
     'the current recipient. Only two donors. This uses known IDs for evaluation and is not a selector '
     'for editing. CPU 900s 72MiB.',
     dict(plan_factor=PLAN,primary='projected'),['p4491_joint.py','p4491_factor.py'])
def signs(x):return np.where(abs(x)<1e-12,0,np.sign(x))
def predictors(q):
    w=np.load(joint.D/'pred.npz')
    a=np.arange(2*HOLD)
    def adv(x):return x[a^1]-x[a^3]
    def sim(x):return (adv(pair.unit(x))*pair.unit(x)).sum(-1)
    def projection(x):
        result=np.zeros(len(a))
        for i,l in enumerate(HEAD):
            P=f64(np.load(span.D/f'b{l}.npz')['O'])
            b0=P.T@P
            z=x[:,128*i:128*(i+1)];am=np.linalg.norm(z,axis=1,keepdims=True)
            def err(j):
                v=pair.unit(z[a^j])*am-z
                return (v*(v@b0)).sum(1)
            result+=err(3)-err(1)
        return result
    v0=np.hstack([packet(l,q)[2].sum(1) for l in HEAD])/al.parts(q)[1][:,None]
    spelling=al.oldp.words(q['cases'])
    def centered(z):return sim((z-z[:DEV].mean(0))[DEV:])
    return dict(projected=projection(w['full'][DEV:]),signed=projection(w['signed'][DEV:]),
                fixed=projection(w['full_flat'][DEV:]),V=centered(v0),spell=centered(spelling),always=np.ones(len(a)))
def run(q,s):
    save(D/'source.json',dict(grid=digest(q),factor=file_sha(factor.D/'index.json')))
    np.savez(D/'forecasts.npz',**predictors(q))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('start',0,4)
    p0=predictors(q);a=np.load(D/'forecasts.npz')
    need(all(np.allclose(a[k],v,rtol=1e-10,atol=1e-10) for k,v in p0.items()),'prediction drift')
    s0=np.load(factor.D/'scores.npz');f=fam(q);groups=labelsets(q)
    out={};tab=[];summary=[];gaps={};log('targets',1,4)
    for key,raw in s0.items():
        y=center(raw)
        def err(k):return ((y[:,factor.idx(k)]-y[:,factor.idx('v')])**2).sum(1)
        gaps[key]=err('neighborN')-err('aliasN')
    for i,frame in enumerate(FRAMES):
        sl=slice(i*HOLD,(i+1)*HOLD);r=out[frame]={}
        idx0=np.arange(HOLD)//8*2+np.arange(HOLD)%4//2
        classify=lambda x,y:(1+signs(x)*signs(y))*.5
        r['precision']=aggregate(classify(gaps['native'][sl],gaps['tail32'][sl]),f)
        for mode,g0 in gaps.items():
            g=g0[sl];hit={k:classify(x[sl],g) for k,x in p0.items()}
            scores={k:aggregate(v,f) for k,v in hit.items()}
            gains={k:aggregate(hit['projected']-v,f) for k,v in hit.items() if k!='projected'}
            stable=aggregate(classify(g,g0[np.arange(sl.start,sl.stop)+HOLD*(1-2*i)]),f)
            sub={k:float(hit['always'][v[idx0]].mean()) for k,v in groups.items()}
            r[mode]=dict(scores=scores,gains=gains,stable=stable,subgroups=sub,
                  passed=bool(scores['projected'][0]>=.60 and all(v[0]>=.05 and v[1]>0 for v in gains.values())))
            summary.append(dict(frame=frame,mode=mode,**{k:v[0] for k,v in scores.items()},stable=stable[0],**sub))
        log(frame,2+i,4)
    for j,row in enumerate(q['cases'][DEV:]):
        tab.append(dict(case=row['case_id'],name=row['noun'],field=row['field'],**{k:float(x[j]) for k,x in {**p0,**gaps}.items()}))
    log('done',4,4)
    return out,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
