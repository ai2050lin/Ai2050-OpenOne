"""Nested finite and linear models. No target-state data used by the estimator."""
from p4496_base import *
import p4496_record as engine,p4496_energy as en
ROOT=BASE/'finite2';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='a03c9a312a1501cc413e647d66c4df0bcd3e56e027915c86323eb78b31cbfcbe'
def arm(key,rule,dose=1.,start=6,end=31,spin=False):
    return dict(key=key,rule=rule,dose=dose,start=start,end=end,spin=spin)
ARMS=[arm(k,v) for k,v in [('linear',''),('R','R'),('A','A'),('M','M'),('RA','RA'),('RM','RM'),('AM','AM'),('joint','RAM')]]
ARMS+=[arm(k,'RAM',1.,a,b0) for k,a,b0 in [('early',6,13),('mid',13,21),('late',21,31),('to20',6,21),('from13',13,31)]]
ARMS+=[arm('spin','RAM',spin=True)]
ARMS+=[arm(k+str(level),rule,level) for level in ds.BR if level!=1.
       for k,rule in ([('joint','RAM')] if level<0 else [('joint','RAM'),('R','R'),('A','A'),('M','M')])]
KEYS=[a['key'] for a in ARMS]
idx=KEYS.index
BAD='95896ca892b0285251e8c1daa2a56c8f589a7ea64b0116a01282b3d8f3dc8703'
def prior():
    prior96();checkmod(en,PAR)
    d=BASE/'finite'/'local'
    need(file_sha(d/'index.json')==BAD and read(d/'index.json')['state']=='failed' and src.inventory(d)==read(d/'index.json')['files'],'failure')
def design():
    return plan96(__file__,'finite2','保留失稳记录并按方法核验物名有限步预报',
       '大扰动传到 V 的偏差不能靠单独更新归一化解决，至少一类局部非线性可在有限预算下预报跨部位的颜色变化。',
       '固定自然前缀，仅对物名词片计算局部增量。R 为残差 RMS，A 为含头内归一化的注意力，M 为 SiLU 与乘积。其余一阶。',
       'P4495 Qwen3-14B exposed 680 unique name spans, 1360 evaluation rows. B5..12 centred half subtraction. '
       'Full factorial at unit dose. Restricted windows B6..12,13..20,21..30 (30 is V input norm only), '
       'to20/from13, rolled full control. Lower doses first three factors and joint, reverse joint. '
       'Re-anchor each increment on clean BF16. Validate first group exact local finite differences <.001 and '
       'overall old linear head replay <.001 relative. No empirical perturbed input. Primary compare each '
       'partial to old tangent and full-dose rolled source, nominal V, native ten colors via fixed J. '
       'Require R>.50 plus gain>=.10 lower>0 vs tangent, >=.05 lower>0 vs spin on both contrasts and '
       'frames per readout. Joint is computation reference only. Small dose and reverse descriptive. '
       'Known data, family resampling 4000 seed4475. CUDA 2700s disk 72MiB. Retry after nonfinite tensor. Preserve raw arrays. Reject whole rule if any energy or prediction nonfinite. Never clip.',
       dict(arms=ARMS,energy_index=PAR,failed=BAD),['p4496_energy.py','p4496_field.py','p4496_finite.py','p4496_record.py'],True)
@threadpool_limits.wrap(limits=3)
def run(q,s):engine.collect(D,q,ARMS)
def check(y,p,c,u,f):
    r=measure(y,p,c,f);t=measure(y,p,u,f)
    for fr in FRAMES:
        for metric,w in r[fr].items():
            w['wrong']=t[fr][metric]
            w['qualified']=bool(w['passed'] and w['R'][0]>.5 and w['gain'][0]>=.10 and w['wrong']['passed'])
    return r
def make_table(out,key,mode,results):
    for fr in FRAMES:
        for part,w in results[fr].items():
            out.append(dict(arm=key,mode=mode,frame=fr,contrast=part,R=w['R'][0],low=w['R'][1],high=w['R'][2],
                            gain=w['gain'][0],gainLow=w['gain'][1],tangent=w['simple'][0],qualified=w['qualified']))
def fixedJ():
    j=np.load(rev.D/'full.npy')[DEV:].astype(float)
    return lambda dx:ten(np.einsum('nki,ni->nk',j,dx))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    v=np.load(D/'estimate.npy').astype(float);data,_,active=ds.data(q);need(active,'real dose')
    f=fam(q);out=[];tab=[];rows=crosscheck(q);J=fixedJ()
    lin=np.load(st.D/'trace.npy')[:,0].astype(float)
    err=rel(v[:,idx('linear')],lin)
    need(err<.001,'linear identity '+str(err))
    invalid=read(D/'source.json')['invalid']
    need(not set(invalid)&{'linear','spin','joint'},'required reference')
    r=dict(invalid=invalid,error=err,local=max(read(D/'source.json')['errors']))
    for j,a in enumerate(ARMS):
        key=a['key'];d=a['dose'];target=ds.BR.index(d)
        if key in invalid:continue
        pr=v[:,j];tg=lin*d;spin=v[:,idx('spin')]*d
        z=r[key]={}
        for m in ['V','native','score32','tail32']:
            y=data[m][:,target]
            p,c,u=(pr,tg,spin) if m=='V' else (J(pr),J(tg),J(spin))
            z[m]=check(y,p,c,u,f)
            make_table(out,key,m,z[m])
        if j%5==0 or j+1==len(ARMS):log('score',j+1,len(ARMS))
    for i,row in enumerate(rows):
        target=data['V'][i,ds.BR.index(1.)]
        tab.append(dict(case=row['case_id'],name=row['noun'],
           **{a['key']:float(np.linalg.norm(v[i,j]-target)) for j,a in enumerate(ARMS) if a['dose']==1. and a['key'] not in invalid}))
    return r,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
