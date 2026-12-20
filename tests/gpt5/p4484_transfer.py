"""Diagnostics on the exposed early ablation arms: rescue, joint K/V, cross-alias consistency."""
import p4484_route as rt
from p4484_map import *
ROOT=BASE/'transfer';D=ROOT/'local';PF=ROOT/'preflight.json'
REF0='acb693b7b7d206561993fb1477b8e8faf3de1eb71da0cd2d8c49c3fc357b830a'
RULE=('Exposed P4484 route. Is the response tied to species identity or generic disruption? Report KV minus '
 'K and V recovery, paired projection difference vs active and rotated shocks each >.05 with lower>0 for '
 'specificity. Test absolute cross-name reproducibility by exchanging the two names in predicted recovery '
 'contrasts (A-B per part), R>.1 lower>0 and paired assignment lower>.5. No tuning. Report recovery '
 'of native first group, and fresh losses (including unclassified), separate originally reference-matched '
 'flowers. Report disruption risk from hs15 original minus ablated direct old decoder projection norm for '
 'corresponding organ, compare inverse token margin and perturbation dose. Ties fractionally share top '
 'quarter. Require >=20 changes, paired +10pp and family lower>0 over each. Development only. CPU 600s 2MiB.')
def design():
    return init(__file__,'transfer','早层扰动能否跨别名识别，救回与新增损伤',
      '键值联合恢复的响应可跨别名辨别同色物种，并超出一般扰动恢复。',
      '复用封存干预，按科检验投影、同属配对、逐题新损失与分差风险基线。',RULE,
      read(rt.D/'questions.json'),dict(parent=REF0),['p4484_map.py','p4484_align.py','p4484_prefix.py','p4484_route.py'],
      layers=[2,3,4,15,28,30,34,40],boundary='Prior route arms only')
def prior():
    b.prior(rt);need(file_sha(rt.D/'index.json')==REF0,'route')
def run(q,s):
    log=logger(D,600);log('read',0,1);save(D/'questions.json',q);log('ready',1,1)
def top(x):
    n=len(x)//4;v=np.sort(x)[-n];h=(x>v).astype(float);h[x==v]=(n-h.sum())/(x==v).sum()
    return h
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(read(D/'questions.json')==q,'questions')
    raw=np.load(rt.D/'scores.npy')
    pick=b.color(raw.reshape(-1,16),q).reshape(680,-1);words=q['cases'];groups=prev.fam(q)
    fam=np.array([u['family'] for u in words])
    strict=np.array([i<340 and v['gold']==pick[i,0] for i,v in enumerate(words)])
    report={};stats=[];tab=[]
    y=rt.direction(center(raw));terms={};shocks={}
    for g in rt.BR[1:]:
        i=rt.loc(g);ini=pick[:,i]!=pick[:,0]
        for arm in rt.OPS:
            j=rt.loc(g,arm);lost=pick[:,j]!=pick[:,0]
            both=(pick[:,0]>=0)&(pick[:,i]>=0)
            stats.append(dict(group=g,arm=arm,changed=int(ini.sum()),rescued=int((ini&~lost).sum()),
                rescued_color=int((ini&~lost&both).sum()),new=int((~ini&lost).sum()),remain=int(lost.sum()),
                strict=int(strict.sum()),initial_strict_loss=int((strict&ini).sum()),rescued_strict=int((strict&ini&~lost).sum()),
                new_strict=int((strict&~ini&lost).sum())))
        effect=lambda tag:y[rt.loc(g,tag)]-y[i]
        w=y[0]-y[i];den=(w*w).sum(1)
        joint=effect('kv')-effect('k')-effect('v')
        terms[g]=((effect('kv')*w).sum(1),den)
        shocks[g]=(joint*w).sum(1)
        h=effect('kv').reshape(85,2,2,11)
        rev=h[:,:,::-1].reshape(85,-1);acc=(1+np.sign((h[:,:,0]*h[:,:,1]).sum((1,2))))*.5
        A=ci(acc,groups);Y=effect('kv');R0=flow.prev.ratio((Y**2-(Y-rev)**2).sum(1),(Y*Y).sum(1),groups)
        report[g]=dict(nonadd=flow.prev.ratio(shocks[g],den,groups),assignment=A,alias=R0,
            alias_pass=bool(A[1]>.5 and R0[0]>.1 and R0[1]>0))
    def paired(g):
        x,y=terms['target'];u,v=terms[g]
        _,ids=np.unique(groups,return_inverse=True);draw=np.random.default_rng(4475).integers(ids.max()+1,size=(4000,ids.max()+1))
        sm=lambda z:np.bincount(ids,weights=z)[draw].sum(1)
        return [float(x.sum()/y.sum()-u.sum()/v.sum()),*np.quantile(sm(x)/sm(y)-sm(u)/sm(v),[.025,.975]).tolist()]
    report['specificity']={g:paired(g) for g in ['strong','wrong']}
    dx=np.load(rt.D/'block14.npz')['direct'].astype(float).reshape(680,4,2,11)
    rows=np.arange(680);d=dx[rows,1,rows//340]-dx[rows,0,rows//340]
    mag=np.sqrt(sum(np.load(rt.D/f'block{l}.npz')['dose'][:,0].astype(float)**2 for l in rt.EARLY))
    risk=dict(projection=top(np.linalg.norm(d,axis=1)),dose=top(mag),gap=top(raw[:,0,14]-raw[:,0,13]))
    changed=(pick[:,rt.loc('target')]!=pick[:,0]).astype(float)
    dif={k:flow.prev.ratio(changed*(risk['projection']-risk[k]),changed,fam) for k in ['gap','dose']}
    report['risk']=dict(changes=int(changed.sum()),hit={k:float(x@changed) for k,x in risk.items()},delta=dif,
       passed=bool(changed.sum()>=20 and all(x[0]>=.1 and x[1]>0 for x in dif.values())))
    for i,x in enumerate(words):
        tab.append(dict(id=x['case_id'],name=x['noun'],part=x['field'],strict=bool(strict[i]),change=int(changed[i]),
            projection=float(risk['projection'][i]),dose=float(risk['dose'][i]),gap=float(risk['gap'][i])))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
