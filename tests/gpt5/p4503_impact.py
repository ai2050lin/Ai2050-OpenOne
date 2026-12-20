"""Where the proposed restricted intervention disagrees with the full V swap."""
from p4503_base import *
import p4503_split as sp,p4503_groups as gr,p4503_bridge as br,p4503_partners as par
ROOT=BASE/'impact';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='6a0d87a4a218700c92a9ebc6cabb28f08211a8a615230f7e61798d9f721b6df8'
SUB='5be4c94f1b67c7c256e1e649ee52aaae7f3c3bebf7266b6a3efd668aa05e38bf'
def prior():prior03();checkmod(par,PAR);checkmod(br,SUB);checkmod(sp,par.SUB);checkmod(gr,par.PAR)
def design():
    return plan03(__file__,'impact','局部值信号能否同时复现两名称和同属近邻的首位',
      '若受限信号可以无损替代完整 V，必须在共同切换的四层背景中复现变化且不新增首位分歧。',
      '复用 split、groups、partners 与 bridge。以其他四层已切换时 B25 不变和换前文 V 为两端，分别在无减量和共用减量下按题、属、原花色稳定属核对。核对同属错配与异名转移。',
      'Exposed diagnostic. At a fixed other-four context, use 11-color top. Require exact endpoint and '
      'zero extras in all 85 genera, stratify baseline stable 21 separately. Count repeated errors with '
      'same ordered pair across precision, behavior not fact protection. No new model call. CPU900s 72MiB.',
      dict(parent=PAR,bridge=SUB),['p4503_split.py','p4503_groups.py','p4503_bridge.py','p4503_partners.py',
      'p4503_interaction.py','p4503_select.py','p4503_engine.py'])
def run(q,s):save99(D,q,PAR)
def topdata():
    for mode in ['native','tail32']:
        ties={}
        def top(mod):
            raw=np.load(mod.D/'scores.npz')[mode][:,:,:11]
            t=raw.argmax(2)
            ties[id(t)]=(raw==raw.max(2,keepdims=True)).sum(2)>1
            return t
        a,b,c,d=map(top,[sp,gr,br,par])
        arms={'none':(a,8),'V':(a,10),'K':(a,11),'cue':(a,12),'after':(a,13),
             'pair':(b,11),'noPair':(b,15),'g6':(b,9),'g3':(b,6),'q32':(b,13),'cuePair':(d,15)}
        for k in ['lateBySolo','alias','other','peer','wording','mean','roll','G7']:arms[k]=(c,br.NAMES.index(k))
        for off,label in [(0,'natural'),(16,'pooled')]:
            yield mode,label,{k:z[:,off+h] for k,(z,h) in arms.items()},{k:int(ties[id(z)][:,off+h].sum()) for k,(z,h) in arms.items()}
def score(q,s,first):
    known=jt.rowsets(q);rep={};out=[];tab=[];memo={}
    for mode,label,x,ties in topdata():
        base=x['none'];target=x['V'];changed=base!=target
        r=rep[mode+'_'+label]={}
        for k,u in x.items():
            bad=u!=target
            anybad=bad.reshape(2,85,8).any((0,2))
            item=r[k]=dict(n=int(changed.sum()),replicated=int((changed&~bad).sum()),extra=int((~changed&bad).sum()),
                 bad=int(bad.sum()),affected=int(anybad.sum()),stableAffected=int(anybad[known].sum()),
                 strict=bool(not bad.any() and not ties[k] and not ties['V']),ties=ties[k])
            if mode=='native':memo[label,k]=(u,target)
            else:
                p,v=memo[label,k];r[k]['repeat']=int((bad&(u==p)&(v==target)).sum())
            out.append(dict(target=mode+'_'+label,arm=k,bad=item['bad'],affected=item['affected'],stable=item['stableAffected'],
                       changed=item['n'],copied=item['replicated'],extra=item['extra'],strict=item['strict']))
        for i,row in enumerate(testrows(q)):
            tab.append(dict(case=mode+'_'+label+'_'+row['case_id'],noun=row['noun'],stable=bool(known[(i%680)//8]),
                    **{k:q['design']['colors'][v[i]] for k,v in x.items()}))
    if first:cpu_log(D)('done',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
