"""Old donor readouts. Distinguish ranking fidelity, identity and rejection before computing a fuller derivative."""
from p4494_base import *
import p4494_margin as failed
BAD='82586334d56bc25c29490d937a388f22733413b99bbcf89d5ed65d91f329796d'
ROOT=BASE/'contrast';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():
    prior94()
    ix=read(failed.D/'index.json')
    need(file_sha(failed.D/'index.json')==BAD and 'ValueError: contrast' in ix['error'] and ix['files']==src.inventory(failed.D),'failed parent')
def design():
    return plan94(__file__,'contrast','排除白色、改换问法并按预测间隔拒识',
      '去白后预报仍准确，大间隔下误配排序可以识别，但不等于同一物种。',
      '复用冻结的三方向导数，比较全色、十色、白色、换问法。固定阈值后对照真实异名偏好。只读旧结果。',
      'Restore exact zero sum in FP64 before white projection after P4494 margin float32 drift. Primary: after dropping white, >=.75 accuracy, beats always-alias and white-only (on the same '
      'ten-score label) by .05 lower>0. Full alternate wording carries BOTH input directions and state, '
      'a joint control. Require local minus joint >=.05 lower>0 for wording sensitivity. '
      'Abstain when |error difference|/(sum errors+1e-15) < .30 (ten). Require >=.25 coverage '
      'and accuracy >=.90 with lower>.80. Identity diagnostic uses only accepted predicted alias, '
      'not a new selector. Both wordings and precisions, family 4000 seed4475. CPU 900s 72MiB.',
      dict(margin=.30,failed=BAD),["p4494_margin.py"])
def run(q,s):save(D/'source.json',dict(grid=digest(q),previous=REF94))
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('start',0,4);rows=crosscheck(q);f=fam(q)
    g=center(natural());v=ten(g);white=g[:,:,9:10]*np.sqrt(1.1)
    gap0=gap(v);a=np.abs(gap0)/(dist(v).sum(1)+1e-15);mask=a>=.30
    need(np.allclose(gap(g),gap0+gap(white),rtol=1e-6,atol=1e-8),'contrast')
    r=dict(max_residual=float(np.max(abs(natural().sum(-1)))),max_error=float(np.max(abs(gap(g)-gap0-gap(white)))));tab=[];out=[];i0=0
    for mode in MODES:
        y=truth(mode);lab=gap(ten(y))
        h=hit(gap0,lab)
        for i,name in enumerate(FRAMES):
            sl=rowslice(i);record=r.setdefault(mode,{})[name]={}
            controls=dict(always=np.ones(N),white=gap(white),all=gap(g),swap=gap0[sw()])
            hits={k:hit(z,lab) for k,z in controls.items()}
            record['wins']={k:aggregate(z[sl],f) for k,z in dict(**hits,ten=h,full11=hit(gap(g),gap(y)),
                truthAgreement=hit(lab,lab[sw()]),truth11Agreement=hit(lab,gap(y)),choiceAlias=hit(gap0,np.ones(N))).items()}
            record['gain']={k:aggregate((h-z)[sl],f) for k,z in hits.items()}
            fields={k:np.array([row['field']==k for row in rows]) for k in ['flower','fruit']}
            for k,m in dict(accepted=mask,rejected=~mask,**fields).items():
                record[k]=dict(coverage=aggregate(m[sl]*1.,f),acc=rate(h[sl],m[sl],f),
                         alias=rate(hits['always'][sl],m[sl],f),n=int(m[sl].sum()),
                         chosenAlias=rate(h[sl],(m&(gap0>0))[sl],f),nAlias=int((m&(gap0>0))[sl].sum()))
            u=record['accepted'];w=record['wins'];t=record['gain']
            ok=lambda x:x[0]>=.05 and x[1]>0
            record['ten_pass']=w['ten'][0]>=.75 and ok(t['always']) and ok(t['white'])
            record['swap_pass']=ok(t['swap'])
            record['select_pass']=u['coverage'][0]>=.25 and u['acc'][0]>=.90 and u['acc'][1]>.80
            need(abs(w['full11'][0]-read(cells.D/'conclusion.json')[mode][name]['wins']['gradient'][0])<1e-8,'prior')
            out.append(dict(mode=mode,frame=name,**{k:z[0] for k,z in w.items()},
                      n=u['n'],acc=u['acc'][0],alias=u['alias'][0],nAlias=u['nAlias'],precision=u['chosenAlias'][0]))
            i0+=1;log('score',i0,4)
        for j,t0 in enumerate(rows):
            tab.append(dict(mode=mode,case=t0['case_id'],noun=t0['noun'],g=float(gap0[j]),truth=float(lab[j]),
               margin=float(a[j]),accept=bool(mask[j]),hit=float(h[j])))
    return r,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
