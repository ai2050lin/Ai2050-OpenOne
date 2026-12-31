"""Describe timing after removal: displacement, reactivation, or same decision with no contribution from the group."""
from p4787_stats import *
def timing(tag):
    p=R/tag;g=table(output(tag))
    e={}
    with (atlas/f'{tag}_content.csv').open(encoding='utf-8-sig')as f:
        for r in csv.DictReader(f):
            if r['label']=='target': e[int(r['row']),r['arm']]=r
    def text(i,k):return g[i][k]['text'].strip()
    def rec(i,k):
        raw=e[i,'natural'];a=e[i,k]
        return dict(row=i,original=text(i,'natural'),response=text(i,k),originalStep=int(raw['decision']),step=int(a['decision']),
                   peakBefore=int(raw['peakUnit']),peakAfter=int(a['peakUnit']),zBefore=float(raw['z']),zRawAfter=float(a['z']),
                   zEffectiveAfter=0 if k=='off'and int(a['decision'])<2 else float(a['z']))
    def arm(k):
        okids=[i for i in test if (i,k)in e]
        records=[rec(i,k)for i in okids if text(i,k)!=text(i,'natural')]
        def step(i,k):return min(2,int(e[i,k]['decision']))
        return dict(kept=len(okids),timing=[[sum(step(i,'natural')==u and step(i,k)==v for i in okids)for v in range(3)]for u in range(3)],
                    changed=records,delayed=[r['row']for r in records if r['originalStep']<2<=r['step']],
                    restoredText={a:sum(text(i,'natural')==text(i,a)for i in okids if text(i,k)!=text(i,'natural'))for a in ['rephrase','same','other']})
    results={k:arm(k)for k in ['off','equal']}
    write(p/'reentry.json',results)
    print(tag,[(k,v['timing'],len(v['changed']),v['delayed'],v['restoredText'])for k,v in results.items()])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:timing(tag)
