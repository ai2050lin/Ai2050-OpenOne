"""Does a second-order law warn when a shared name perturbation changes only one flower?"""
from p4496_base import *
import p4496_switch as sw,p4496_product as pr
ROOT=BASE/'risk';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='ea820398fb69b155729e9c6650322ac809e63eca1707922640a6193a847b47a9'
OTHER='508d1f0cf253cab319569fa7a670675e2d029876e3fc5777016b79dcce5c40b8'
EXTRA=['quadratic','mix','curve','linGate']+[k+str(n) for n in pr.KLIST for k in ['second','first','fixed']]
def prior():pr.prior();checkmod(pr,PAR);checkmod(sw,OTHER)
def design():
    return plan96(__file__,'risk','二阶预报能否警示花果和同色近邻的变化',
      '连续幅度可预测的局部规则也应能预警单个候选首位改变，真实的邻居共同变化和孤立变化须分开检验。',
      '把预报的两头变化通过冻结 J 加到各题自然十一色分数，比较同物花果、同属同名型两物四问及双名双问法。',
      'P4495 full minus, prior switch outputs already seen. Newly assess quadratic and sparse K against '
      'prior linear and margin, exposure diagnostic only. Same 20 positive threshold, precision and recall '
      '>=.70, F1 gain>=.05 lower>0 vs each, separately single, co-switch and exactly one flower with '
      'other flower and both fruit calls unchanged, restricting last to baseline both flowers correct. '
      'Also inspect any changed four-cell pattern and two flower flips for reference. Count persistent '
      'isolated changes (same species same new label in both names and wordings from 11-way correct flowers). '
      'One shared perturbation only, not a chosen edit or causal spill from one name to another. No tuning. '
      'Report cases 304/305. Exclude all numerical failures. CPU 900s 72 MiB family4000 seed4475.',
      dict(product=PAR,switch=OTHER,methods=EXTRA),['p4496_energy.py','p4496_field.py','p4496_record.py',
        'p4496_finite.py','p4496_finite2.py','p4496_switch.py','p4496_product.py'])
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=PAR,other=OTHER))
def forecasts(q):
    rows,base0,y,_,b0,z,calls=sw.predict(q)
    calls={k:calls[k] for k in ['unchanged','linear','margin','RM','to20','joint']}
    J=np.load(rev.D/'full.npy')[DEV:].astype(float)
    x=np.load(pr.D/'estimate.npy').astype(float)
    bad=read(pr.D/'source.json')['invalid']
    for k in EXTRA:
        if k not in bad:
            d=x[:,pr.idx(k)]
            calls[k]=(base0+np.einsum('nij,nj->ni',J,d)).argmax(1)
    a=np.arange(N).reshape(2,85,2,2,2)
    # frame, genus, name form, species, part
    layout=a.transpose(0,1,4,3,2)
    truth=np.array([v['gold'] if v['gold'] is not None else -1 for v in rows])
    flowers=layout[...,0]
    need((truth[flowers[...,0]]==truth[flowers[...,1]]).all() and (truth[flowers]>=0).all(),'two colors')
    good=(b0[flowers]==truth[flowers]).all(-1)
    return rows,b0,z,calls,layout,good
def pattern(v,b0,ix):
    flip=v[ix]!=b0[ix]
    # token positions here index four whole questions, not model positions
    flower=flip[...,0]
    return dict(isolated=(flower.sum(-1)==1)&~flip[...,1].any(-1),
       twoFlowers=flower.all(-1),cochange=flip.all(-1),any=flip.any((-1,-2)))
def persist(v,b0,layout,good):
    mask=good.all((0,2))
    counts=[]
    for j in range(2):
        ids=layout[...,j,0];new=v[ids]
        f=v[layout]!=b0[layout]
        same=(new==new[:1,:,:1]).all((0,2))
        single=(f.sum((-1,-2))==1)&f[...,j,0]
        counts.append(int((mask&same&single.all((0,2))).sum()))
    return counts
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('start',0,2)
    rows,b0,z,calls,layout,good=forecasts(q);f=fam(q)
    r=dict(persistent=dict(baseline=int(good.all((0,2)).sum()),actual=persist(z,b0,layout,good)))
    out=[];tab=[]
    for i,fr in enumerate(FRAMES):
        a=layout[i];sl=rowslice(i)
        yy=pattern(z,b0,a)
        variants={k:pattern(v,b0,a) for k,v in calls.items()}
        rr=r[fr]=dict(eligible=int(good[i].sum()))
        rr['single']=sw.binary(z[sl]!=b0[sl],{k:v[sl]!=b0[sl] for k,v in calls.items()},np.ones(680,bool),f)
        for name,obs in yy.items():
            branches={k:p[name] for k,p in variants.items()}
            mask=good[i]
            if name=='cochange':mask=np.ones_like(obs)
            rr[name]=sw.binary(obs,branches,mask,f)
        for k,v in calls.items():
            for m in ['single']+list(yy):
                b1=rr[m][k]
                out.append(dict(frame=fr,mode=m,method=k,positive=b1['positive'],called=b1['called'],hits=b1['hits'],
                           precision=b1['precision'],recall=b1['recall'],f1=b1['f1'],passed=b1['passed']))
        log('frame',i+1,2)
    colors=q['design']['colors']
    for i,row in enumerate(rows):
        tab.append(dict(case=row['case_id'],name=row['noun'],before=colors[b0[i]],actual=colors[z[i]],
                    **{k:colors[v[i]] for k,v in calls.items()}))
    r['example']=[tab[j] for j in [1281,1283,1285,1287]]
    return r,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
