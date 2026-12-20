"""Exposed falsification: can recorded B34 U9998 alone determine the winner under these interventions?"""
from p4506_base import *
import p4506_unit as uu,p4506_replay as rr
ROOT=BASE/'counter';D=ROOT/'local'
PAR='df83b685f7753ef07488673612c75d7996e1be077a7a9e279ca3fd1f9239f78a'
TEST=[['four',16,31],['two',16,21],['adjacent',16,26],['single28',16,17],['single30',16,20],['boundary',6,7]]
def prior():
    uu.prior()
    need(file_sha(uu.D/'index.json')==PAR and src.inventory(uu.D)==read(uu.D/'index.json')['files'],'unit')
def design():
    return plan06(__file__,'counter','相同原生 9998 乘积能否对应不同首选色',
      '若同题的答案颜色完全由该次前向中 9998 的原生乘积决定，固定头前后乘积逐位相同就不应改变颜色首位。',
      'wild sage 已暴露。复用 replay，测全部题及去掉该属。仅检验原生乘积单独决定颜色的强命题。尾段 FP32 不代表其内部单元也相同。',
      'One exact BF16 bit match and native flip without ties suffices for this conditional counterexample. Also count same transition with FP32 tail, and margins>.25 both endpoints and both precisions. '
      'No mediation or necessity inference. Four vs none primary, others descriptive. No new model call. CPU900s 72MiB.',
      dict(parent=PAR,arms=TEST),['p4506_'+k+'.py' for k in ['entry','terminal','replay','unit','suffix','value']])
def run(q,s):save99(D,q,PAR)
def score(q,s,first):
    rows=testrows(q);colors=q['design']['colors'];masks=sub06(q)
    unit=np.load(rr.D/'unit.npy');u=f64(unit);data=np.load(rr.D/'scores.npz')
    x,y=(data[k][...,:11].astype(float) for k in ['native','tail32'])
    num=np.arange(N)%680//8
    i=next(i for i,r in enumerate(rows) if r['case_id']=='profile.main.102.flower.common.NP')
    rep={};out=[];tab=[]
    for key,h,k in TEST:
        match=unit[:,h]==unit[:,k]
        a,b0,c,d=x[:,h],x[:,k],y[:,h],y[:,k]
        m,w,t,z=[v.argmax(-1) for v in [a,b0,c,d]]
        gaps=np.stack([margin(v) for v in [a,b0,c,d]],1)
        flip=(m!=w)&(gaps[:,:2].min(1)>0)
        both=flip&(m==t)&(w==z)&(gaps.min(1)>0)
        r=rep[key]={}
        for label,mask in dict(all=masks['all'],otherGenus=num!=num[i],equal=masks['equal'],stableFlower=masks['stableFlower']).items():
            r[label]=dict(total=int(mask.sum()),same=int((match&mask).sum()),flips=int((flip&mask).sum()),
                counter=int((flip&match&mask).sum()),repeat=int((both&match&mask).sum()),
                large=int((both&match&mask&(gaps.min(1)>.25)).sum()))
            out.append(dict(target=key,arm=label,**r[label]))
        for j,row in enumerate(rows):
            tab.append(dict(case=key+'_'+row['case_id'],name=row['noun'],bitEqual=bool(match[j]),U0=float(u[j,h]),U1=float(u[j,k]),
                pre=colors[int(m[j])],post=colors[int(w[j])],fpPre=colors[int(t[j])],fpPost=colors[int(z[j])],
                gapNative=float(gaps[j,:2].min()),gapBoth=float(gaps[j].min()),repeat=bool(both[j]&match[j])))
    if first:cpu_log(D)('complete',1,1)
    return rep,tab,out
if __name__=='__main__':launch06(ROOT,design,run,score,prior,False)
