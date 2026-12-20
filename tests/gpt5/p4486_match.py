"""Distinguish derivative sign prediction from unordered alias assignment. Exposed post-analysis."""
import p4486_pair as pair, p4486_tangent as tan, p4486_effect as eff, p4486_risk as risk
from p4486_pair import *
ROOT=BASE/'match';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='8605237453d3cd69a676e7a832d84b034e573c69846a7c720027b7912edb5e3a'
def design():
    return init(__file__,'match','隐藏学名俗名配对，排除少量大效应主导预报',
        '预测给定异名方向会帮助或妨碍操作不保证能找对名称。检验不告诉匹配时模型能否选对，以及预报在微弱样本上是否仍有效。',
        '两份名称表独立排序，候选二选一。符号等变处理已测一正一负干预，比较拼写、原方向、导数、强激活和坐标错位。',
        'Exposed post-analysis. Lexically sort common and scientific independently. Suppress true pairing by '
        'sign-equivariance: both possible assignments produce exactly opposite predicted effects when alias direction '
        'changes sign with own receiver context fixed. Supply only unsigned confidence at abstention, .2 fixed '
        'in risk. Predict closest orientation. Report coverage, signed accuracy, associations and response sign, '
        'no new blind data. Handle zero scores as half. Drop largest 10% of actual response energy by genus '
        'for sensitivity only, report per-question and per-pair R>0, median. Exclude natural/target ties from '
        'sensitivity AUC. Compare sign of donor decision across roles, shared tokens, length. CPU 600s.',
        build(),dict(audit=PAR),['p4486_pair.py','p4486_tangent.py','p4486_effect.py','p4486_risk.py'])
def prior():
    need(file_sha(BASE/'verification.json')==PAR,'first')
    for mod in [pair,tan,eff,risk]:b.prior(mod)
def run(q,s):
    log=logger(D,600);log('ordering',0,1)
    save(D/'parents.json',dict(hash=digest(q),effect=file_sha(eff.D/'index.json')));log('done',1,1)
def orientation(rows):
    # True sign is used here to re-express a measured signed response in independent alphabetical orders.
    # Subsequent assignment sees both antipodal options and a score only; report it as a label-masked replay.
    v=np.array([row['noun'].casefold() for row in rows[::1]]).reshape(170,2,2,2)[:,0]
    need((v[:,0]!=v[:,1]).all(),'unique within both lists')
    return np.prod(np.where(v[:,0]<v[:,1],1.,-1.),axis=1)
def assignment(anonymous,truth,f):
    guesses=np.sign(anonymous);use=abs(anonymous)>=.2
    score=(1+guesses*truth)/2
    return dict(correct=float(score.sum()),rate=ratio(score,np.ones(len(f)),f),
        positive=int(np.sum(truth>0)),total=len(f),kept=int(use.sum()),
        wrong=int((use&(guesses!=truth)).sum()))
def R(x,y):return 1-((x-y)**2).sum(-1)/np.maximum(1e-15,(x*x).sum(-1))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    data=np.load(tan.D/'pred.npz');x=np.load(eff.D/'scores.npy')
    y=center(x);c=b.color(x.reshape(-1,16),q).reshape(N,eff.L)
    f=families(q);rows=q['cases'][:N];truth=orientation(rows)
    dy=data['dy'].astype(float)
    V=lambda k:dy[tan.DIR.index(k),:,:11]
    actual=eff.half(y,'alias');pred=V('alias')
    g=lambda a:a.reshape(170,-1)
    own=V('own');delta=V('alias')
    sc=lambda v:risk.angle(g(own),g(v))
    signed=sc(delta);old=lines(risk.D)
    need(np.allclose(signed,[r['pred'] for r in old]),'score')
    raw=np.array([v['raw'] for v in old]);sp=np.array([v['spelling'] for v in old])
    masked={k:v*truth for k,v in [('linearized',signed),('raw',raw),('spelling',sp),
        ('strong',sc(V('strong'))),('rotation',sc(V('rotation'))),('residual',sc(V('residual')))]}
    # Test whether both receiving name forms independently prefer the same assignment.
    def sign_form(j):
        sub=lambda v:v.reshape(170,2,2,2,-1)[:,:,:,j].reshape(170,-1)
        return np.sign(risk.angle(sub(own),sub(delta)))
    left,right=sign_form(0),sign_form(1)
    a=g(actual);p=g(pred);energy=(a*a).sum(1);per=R(a,p)
    scores=R(actual,pred);stats=[];tab=[];report={}
    def tokens(row):return set(row['ids'][i] for i in row['spans']['N'])
    shared=np.array([bool(tokens(rows[i])&tokens(rows[i+1]) or tokens(rows[i+2])&tokens(rows[i+3])) for i in range(0,N,8)])
    for k,sl in SPLITS.items():
        ix=slice(8*sl.start,8*sl.stop)
        methods={name:assignment(v[sl],truth[sl],f[sl]) for name,v in masked.items()}
        need(all(abs(t['correct']-wins(v[sl]*truth[sl]).sum())<1e-8 for t,v in zip(methods.values(),masked.values())),'equivariance')
        keep=np.argsort(energy[sl])[:int(.9*len(f[sl]))]
        tests=flow.prev.test_forecast(a[sl][keep],p[sl][keep],np.zeros_like(p[sl][keep]),f[sl][keep])
        arms=x[ix];pick=c[ix]
        select=eff.idx('full');good=(arms[:,0,13]>arms[:,0,14])&(arms[:,select,13]>arms[:,select,14])
        change=pick[:,0]!=pick[:,select];gap=arms[:,0,14]-arms[:,0,13]
        roc=lambda z:risk.pack(risk.auc(change[good],z[good],np.repeat(f[sl],8)[good]))
        both=(left[sl]>0)&(right[sl]>0)
        z=dict(assign=methods,keep_R=tests['R'],keep=len(keep),positive=int((per[sl]>0).sum()),
            median=float(np.median(per[sl])),single_positive=int((scores[ix]>0).sum()),single_median=float(np.median(scores[ix])),
            both=int(both.sum()),agree=int((left[sl]==right[sl]).sum()),strict=int(good.sum()),events=int(change[good].sum()),
            risk=roc(gap-dy[6,ix,11]),margin=roc(gap))
        report[k]=z
        for title,where in [('shared',shared[sl]),('disjoint',~shared[sl])]:
            stats.append(dict(panel=k,alias_tokens=title,n=int(where.sum()),matched=int((signed[sl][where]>0).sum()),
              kept=int((abs(signed[sl][where])>=.2).sum()),median_R=float(np.median(per[sl][where])) if where.any() else None))
    for i,v in enumerate(rows):
        j=i//8
        tab.append(dict(i=i,noun=v['noun'],taxon=v['taxon'],field=v['field'],gain_score=float(signed[j]),
          r=float(scores[i]),assignment=str('correct' if signed[j]>0 else 'wrong'),share=bool(shared[j]),
          original=int(c[i,0]),center=int(c[i,eff.idx('center')]),own=int(c[i,eff.idx('own+')]),
          alias=int(c[i,eff.idx('alias+')]),reverse=int(c[i,eff.idx('alias-')]),whole=int(c[i,eff.idx('full')])))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
