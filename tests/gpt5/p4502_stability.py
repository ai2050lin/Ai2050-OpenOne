"""P4502. Precision overlap and family-excluded triage of changed color winners."""
from p4502_base import *
import p4502_warning as warn
ROOT=BASE/'stability';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='35dc4b0c54106c68f919fa69ae2fcebbd66e7c5445ac2173ea061641e220fe4b'
def prior():prior02();checkmod(warn,PAR)
def design():
    return plan02(__file__,'stability','跨精度重复的反例及保留最多两成题复核的漏报',
       '在跨科估计的有限复核预算下，导数修正能比只看原首二差更可靠地捕获首位分歧。',
       '对齐两精度的首位对，分别交换未平均起点和平均造成的分数增量。以其他科的第 20 百分位作风险阈值，测试原生首位差、导数修正后原首位优势、另一部位导数。',
       'Exposed follow-up, no tuning. Primary native own. Ranking residual margin vs original winner, threshold '
       'learned per frame from all other families without endpoint labels. For protective use require zero missed '
       'events, <=.22 referred, plus F1 gain .05 lower>0 over raw and swapped margins, both frames. '
       'Also descriptive tail/anchor hybrid winners (algebra only) and same ordered pair of winners across '
       'precisions. 4000 family draws seed4475, CPU900s 72MiB.',dict(parent=PAR,threshold=.20),['p4502_warning.py'])
def run(q,s):save99(D,q,PAR)
def lead(x,y):
    n=np.arange(len(x));t=x.argmax(1);z=y.copy();z[n,t]=-np.inf
    return y[n,t]-z.max(1)
def swaptest(x,y):
    return x.argmax(1)!=y.argmax(1)
def overlap(x,y,u,v):
    r=swaptest(x,y);s=swaptest(u,v)
    return dict(native=int(r.sum()),tail32=int(s.sum()),shared=int((r&s).sum()),onlyNative=int((r&~s).sum()),
      onlyTail=int((s&~r).sum()),samePair=int((r&s&~swaptest(x,u)&~swaptest(y,v)).sum()),
      changeAnchorOnly=int((r&~s&swaptest(x,u)&~swaptest(y,v)).sum()),
      changeEndOnly=int((r&~s&~swaptest(x,u)&swaptest(y,v)).sum()),
      nativeStartTailStep=int(swaptest(x,x+(v-u)).sum()),tailStartNativeStep=int(swaptest(u,u+(y-x)).sum()),
      ties=[int((np.sum(z==z.max(1,keepdims=True),1)>1).sum()) for z in [x,y,u,v]])
def flags(q,score):
    g=np.repeat(fam(q),8);t=np.zeros(len(g))
    for f in np.unique(g):t[g==f]=np.quantile(score[g!=f],.2)
    return score<=t
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw=raw02('native');higher=raw02('tail32');J=warn.readJ()['full']
    rep={};out=[];tab=[];known=jt.rowsets(q)
    for old,new in [('own','truePart'),('res23','predPart')]:
        i,k=map(mix.idx,[old,new]);x,y=raw[:,i],raw[:,k];u,v=higher[:,i],higher[:,k]
        r=rep[old]=dict(all=overlap(x,y,u,v))
        mask=np.tile(np.repeat(known,8),2)
        r['stable']=overlap(x[mask],y[mask],u[mask],v[mask])
        dx=delta02(old)-delta02(new)
        scores=dict(initial=lead(x,x),full=lead(x,x+act(J,dx)),other=lead(x,x+act(sp02(J),dx)))
        for j,fr in enumerate(FRAMES):
            risk={k:flags(q,one99(z,j)) for k,z in scores.items()}
            a=one99(swaptest(x,y),j)
            f=r[fr]={k:warn.stats0(a,z) for k,z in risk.items()}
            gain=f['gain']={k:warn.gain0(a,risk['full'],risk[k],fam(q)) for k in ['initial','other']}
            f['passed']=bool(f['full']['miss']==0 and f['full']['flagged']<=.22*680 and all(w[0]>=.05 and w[1]>0 for w in gain.values()))
            for k in risk:out.append(dict(target=old+'_'+fr,arm=k,**f[k]))
            for n in range(680):
                h=n+j*680;row=testrows(q)[h]
                tab.append(dict(case=old+'_'+row['case_id'],noun=row['noun'],stable=bool(mask[h]),
                    native=bool(a[n]),tail=bool(u[h].argmax()!=v[h].argmax()),
                    **{k:bool(t[n]) for k,t in risk.items()},**{k+'Lead':float(t[h]) for k,t in scores.items()},
                    **{name:q['design']['colors'][z[h].argmax()] for name,z in zip(['before','after','before32','after32'],[x,y,u,v])}))
    if first:cpu_log(D)('done',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
