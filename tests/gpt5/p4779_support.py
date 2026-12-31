"""Eligibility and transparent example selection. Diagnostic subsets are not new claims."""
from p4779_stats import *
import p4779_stats as d
def main():
    d.load()
    v=read(R/'conclusion.json');e=np.array([g['eligible']for g in v['qualification']])
    valid=d.valid&e[(a%32)//2]
    support=valid&valid[a^4]&valid[a^8]&valid[a^12]
    # For cross-expression transfers both cues and both maps must be eligible.
    transfer=valid&valid[a^2]&valid[a^4]&valid[a^6]
    out={}
    for tag,sel in [('qualified',valid),('complete',support),('twoForms',transfer)]:
        out[tag]={}
        for name,c in [('all',d.valid),('letter',mode==0),('role',mode==1)]:
            i=a[sel&c]
            if not len(i):continue
            out[tag][name]=dict(size=len(i),counts=d.counts(i),windows={w:{p:ci(y,i)for p,y in z.items()}for w,z in d.seg.items()})
            if tag=='complete':out[tag][name]['effects']=d.contrasts(i)
    # For a paired order contrast require both orders. For code require both mappings; weather crosses pointing.
    pairs={}
    for k,off in [('second',8),('RY',4),('weather',1)]:
        mask=valid&valid[a^off]&(effects[k]==1)
        pairs[k]={}
        for name,sub in [('all',valid),('letter',mode==0),('role',mode==1)]:
            i=a[mask&sub];pairs[k][name]=dict(n=len(i),delta=ci(d.gain-d.gain[a^off],i,True))
    out['paired']=pairs
    b=j('off3');q=j('fixGU')
    rescue=valid&d.hit[:,0]&~d.hit[:,b]&d.hit[:,q]
    specific=rescue&~d.hit[:,j('fixequal')]&~d.hit[:,j('fixwrong')]&~d.hit[:,j('fixG')]&d.hit[:,j('fixU')]
    flip=(d.U[:,0]>0)!=(d.U[:,b]>0)
    fail=valid&d.hit[:,0]&~d.hit[:,b]&~d.hit[:,q]
    out['examples']={k:a[c].tolist()for k,c in dict(rescue=rescue,matched=specific,priority=specific&flip&support&transfer,
        fail=fail,newLoss=valid&d.hit[:,b]&~d.hit[:,q],orderChange=specific&~rescue[a^8]&valid[a^8]).items()}
    print({k:(len(t),t[:3])for k,t in out['examples'].items()})
    write(R/'support.json',out)
if __name__=='__main__':main()
