"""Exploratory sensitivity. Leave out entire frames with adverb padding. Do not change primary gates."""
from p4783_stats import *
import p4783_stats as d
def main0():
    d.load()
    affected={r['slot']for r in rows if ' yesterday'in r['text']}
    masks={'full':d.valid,'noAdverb':~np.isin(slot,list(affected)),'eligible':d.passed,'eligibleNew':d.passed&(group!=3)}
    paired=[];events=[]
    for name,e,c in [('word',1,0),('code',1,1),('bare',0,0)]:
        mask=(examples==e)&(code==c)&d.valid
        # Keep the selected quote fixed. Only the competing quote changes between the two conditions.
        peer=a^(4>>who)
        assert np.all(same!=same[peer])and np.all(idx==idx[peer])
        for label,cut in masks.items():
            i=a[mask&cut&~same]
            if not len(i):continue
            for arm in ['H8speaker','H8selected','H8other','H4off','H5match','H4onlyV','H8off','H4H8off','rulePair','samePair','selectedPair','headerPair','allRule']:
                if not e and arm in ['rulePair','samePair','selectedPair','allRule']:continue
                h=j(arm);diff=d.main[:,0]-d.main[:,h]
                left=ci(diff,i);right=ci(diff[peer],i);inter=ci(diff-diff[peer],i)
                paired.append(dict(group=name,scope=label,arm=arm,slots=len(set(slot[i])),n=len(i),
                    different=left[0],same=right[0],contrast=inter[0],lo=inter[1],hi=inter[2],
                    strictDiff=d.hit[i,h].sum(),strictSame=d.hit[peer[i],h].sum()))
            for v in [i,peer[i]]:
                damaged=v[d.hit[v,0]&~d.hit[v,j('H4off')]]
                for k in ['H4restoreV','H4wrong','H4restoreZ','H4rotate','H4onlyV','H8speaker','H8selected','H8other','rulePair','samePair','rule24','rule27','allRule']:
                    h=j(k)
                    if not e and h>=j('rule24')and k!='allRule':continue
                    flip=d.U[v,0]*d.U[v,h]<0
                    change=d.ids[v,0,0]!=d.ids[v,h,0]
                    gained=(d.hit[v,h]&~d.hit[v,0]).sum();lost=(d.hit[v,0]&~d.hit[v,h]).sum()
                    events.append(dict(group=name,scope=label,relation='same'if same[v[0]]else 'different',arm=k,n=len(v),upFlip=flip.sum(),firstChange=change.sum(),
                        both=(flip&change).sum(),gained=gained,lost=lost,h4damage=len(damaged),h4recovered=d.hit[damaged,h].sum(),
                        newLoss=(d.hit[v,0]&d.hit[v,j('H4off')]&~d.hit[v,h]).sum()))
    table('paired.csv',paired);table('switches.csv',events)
    print('positions with extra word in frames',sorted(affected))
if __name__=='__main__':main0()
