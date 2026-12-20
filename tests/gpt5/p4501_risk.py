"""Behavioral counterexamples to interpreting centered double recovery as exact replay."""
from p4501_base import *
import p4501_mix as mix,p4501_joint as joint
ROOT=BASE/'risk';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='6195efc4efcce18636b3738cdd8fdeb5edc7cb5898ba423153fc589e7d84d2ed'
SUB='49524acdfcac3e5311510ed5bff42ecc1d3cf1131dc843a48e4de0641c64a80a'
def prior():prior01();checkmod(mix,PAR);checkmod(joint,SUB)
def design():
    return plan01(__file__,'risk','去白十色恢复能否保持十一候选的实际首位，检查原花色稳定子集',
       '抹平花果传入后的双差恢复能保持原干预的首位，同时不引入额外首位变化。',
       '复用已有 mix 干预。十一色含白分数，分别统计原本变与不变的题，按物种与属聚合最差跨问法表现。保留所有反例。',
       'Post-hoc. Primary truePart vs own and predPart vs res23 paired anchors; direct V vs truePart also '
       'shown. Test 11-centered pooled double recovery >.75 overall and on preexposed 21 baseline stable '
       'flower genera, both wordings. Exact replay requires every switched top reproduced and zero new '
       'switches, both frames. FP32-tail ties broken by fixed order. Not evidence of a persistent edit. '
       '4000 family draws seed4475. CPU900s 72MiB.',
       dict(mix=PAR,joint=SUB),['p4501_field.py','p4501_source.py','p4501_receiver.py','p4501_cross.py','p4501_mix.py','p4501_joint.py'])
def run(q,s):save99(D,q,PAR)
COMPS=[('own','truePart'),('own','trueSpecies'),('res23','predPart'),('res23','predSpecies'),
       ('v','truePart'),('v','end'),('v','fixed'),('v','ratio')]
def score(q,s,first):
    rep={};tab=[];out=[];known=joint.rowsets(q)
    for mode,raw in np.load(mix.D/'scores.npz').items():
        x=center(raw);top=raw[:,:,:11].argmax(2)
        for a,b0 in COMPS:
            i=mix.idx(a);k=mix.idx(b0);old=top[:,0];anchor=top[:,i];alt=top[:,k]
            error=anchor!=alt;sw=anchor!=old;tag=mode+'_'+a+'_'+b0
            fail=error.reshape(2,85,8).any((0,2))
            r=rep[tag]=dict(bad=int(fail.sum()),stableBad=int(fail[known].sum()))
            for j,fr in enumerate(FRAMES):
                def calc(v):return dbl(one99(x[:,0]-x[:,v],j))
                t=calc(i);p=calc(k);den=dot00(t,t);res=dot00(t-p,t-p)
                er=one99(error,j);s0=one99(sw,j);known8=known.repeat(8)
                v=r[fr]=dict(R=stats99(q,t,p)['R'],stableR=float(1-res[known].sum()/den[known].sum()),
                  switched=int(s0.sum()),reproduced=int((s0&~er).sum()),extra=int((~s0&er).sum()),
                  stableMismatch=int(er[known8].sum()),exact=bool(not er.any()),perGenusNegative=int((res>den).sum()))
                out.append(dict(target=tag,frame=fr,**dict(v,R=v['R'][0]),bad=r['bad'],stableBad=r['stableBad']))
            for j,row in enumerate(testrows(q)):
                if error[j]:tab.append(dict(case=tag+'_'+row['case_id'],noun=row['noun'],base=int(old[j]),anchor=int(anchor[j]),
                  other=int(alt[j]),extra=bool(not sw[j]),known=bool(known[j%680//8])))
    if first:cpu_log(D)('done',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
