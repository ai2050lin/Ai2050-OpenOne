"""Post-run event audit. Never count neuron flips as answer flips."""
from p4782_stats import *
import p4782_stats as d
def main0():
    d.load();tr=[];counter=[]
    for name,code in [('word',0),('code',1)]:
      for guide in [1,0]:
        group=('demo_'if guide else 'bare_')+name
        i=a[d.valid&(examples==guide)&((fmt>=2)==code)]
        for k,arm in enumerate(arms):
            if not guide and k>=j('erase24'):continue
            b=j('off')if arm in ['fix','opposite','peer']or k>=j('lock24')else 0
            u=(d.U[i,k]*d.U[i,b])<0
            sw=d.ids[i,k,0]!=d.ids[i,b,0]
            tr.append(dict(group=group,arm=arm,base=arms[b],n=len(i),upFlip=u.sum(),flip=sw.sum(),both=(u&sw).sum(),
                 gain=(~d.hit[i,b]&d.hit[i,k]).sum(),loss=(d.hit[i,b]&~d.hit[i,k]).sum()))
        if not guide:continue
        for t in i[d.hit[i,0]&~d.hit[i,j('off')]]:
            for arm in ['clean','off','lock24','lock27','lockpair','dynRotpair','wrongpair','otherRulepair','fix','peer','opposite']:
                k=j(arm)
                counter.append(dict(group=group,row=t,arm=arm,answer=rows[t]['answer'],actual=d.ids[t,k,0],correct=d.hit[t,k],
                    up=d.U[t,k],product=d.Z[t,k],ruleMargin=d.main[t,k],topicMargin=d.sem[t,k]if not code else None))
    table('transitions.csv',tr);table('damaged.csv',counter)
    cuts=[]
    for label,mask in [('letter',mode==0),('role',mode==1),('PT',idx//2==2),('JK',idx//2==3)]:
        for word in [True,False]:
            i=a[d.valid&(examples==1)&((fmt<2)==word)&mask]
            if not len(i):continue
            for k,arm in enumerate(arms):
                cuts.append(dict(cut=label,form='word'if word else 'code',n=len(i),arm=arm,
                    ok=d.hit[i,k].sum(),delta=(d.main[i,k]-d.main[i,0]).mean(),
                    topic=(d.sem[i,k]-d.sem[i,0]).mean()if word else None))
    table('subsets.csv',cuts)
if __name__=='__main__':main0()
