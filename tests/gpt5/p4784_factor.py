"""Secondary comparisons. Crossed speaker x rule for the pair, single-head contrasts."""
from p4784_stats import *
def analyze():
    # Order 00 clean, 10 rule, 01 speaker, 11 both. Signed margins use recipient labels.
    rec=[json.loads(line)for line in (R/'case_results.jsonl').open(encoding='utf8')]
    ids=np.array([i for i,r in enumerate(rec)if policy[i]and r['causalResult']and r['causalResult']['valid']])
    if not len(ids):return
    arms=read(C/'arms.json')
    j=arms.index
    x=np.array([rec[i]['causalResult']['options']for i in ids])
    i=np.arange(len(ids));m=x[i,:,idx[ids]]-x[i,:,idx[ids]^1]
    value=lambda k:m[:,j(k)]
    clean,rule,speaker,both=[value(k)for k in ['clean','swapPair','wrongPair','samePair']]
    stats={
       'speakerFixed_ruleFlip':clean-rule,
       'ruleFixed_speakerFlip':clean-speaker,
       'sameLabel_bothFlip':clean-both,
       'evenMinusOdd':(clean+both-rule-speaker)/2,
       'ruleFlip_vs_speakerFlip':speaker-rule,
       'swap24Loss_minus_swap27Loss':value('swap27')-value('swap24'),
       'off24Loss_minus_off27Loss':value('off27')-value('off24'),
       'lock27_minus_lock24':value('lock27')-value('lock24'),
       'removePairLoss_minus_sumLoss':value('off24')+value('off27')-value('offPair')-clean,
       'swapPairLoss_minus_sumLoss':value('swap24')+value('swap27')-rule-clean,
       'swap24Loss':clean-value('swap24'),'swap27Loss':clean-value('swap27'),
       'partner_minus_partnerWrong':value('partnerPair')-value('partnerWrong'),
       'lock_minus_lockWrong':value('lockPair')-value('lockWrong')}
    rows2=[]
    for label,mask in [('all',ids>=0),('letter',mode[ids]==0),('role',mode[ids]==1),('alt',pat[ids]==0),('mixed',pat[ids]==1)]:
      for wide in [0,1,2]:
        r=mask&(dual[ids]==(wide%2))
        if not r.any():continue
        for k,y in stats.items():
            v=y[r]
            if wide==2:
                assert np.array_equal(ids[r]+6,ids[mask&(dual[ids]==1)])
                v=y[mask&(dual[ids]==1)]-v
            z=slot[ids[r]];b,l,h=ci(v,z)
            rows2.append(dict(group=label,contrast=k,condition=['single','double','doubleMinusSingle'][wide],n=len(z),frames=len(set(z)),mean=b,lo=l,hi=h))
    table('factor.csv',rows2)
if __name__=='__main__':analyze()
