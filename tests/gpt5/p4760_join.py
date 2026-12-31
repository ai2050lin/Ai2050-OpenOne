"""Score predeclared free behavior, independently of all candidate ranking thresholds."""
from p4760_score import *
from p4760_blind import fragments
from collections import Counter
def review(labels):
    tasks=read(R/'snippets.json');assert len(tasks)==len(labels)==N
    for t,v in zip(tasks,labels):
        assert set(v)<=set('SWGOU') and len(t['candidates'])==len(v),(t,v)
    write(R/'judged.json',[dict(**a,labels=v)for a,v in zip(tasks,labels)])
    key=read(R/'lookup.json');rr=rows();allresults={}
    for k in MODELS:
        texts=fragments(k)
        chart=[None]*N
        for t,v in zip(tasks,labels):
            z=key[str(t['j'])];i=z['idx']
            assert (rr[i]['word'],rr[i]['scene'])==(t['word'],t['scene'])
            assert [t['candidates'][a]for a in z['arms'][k]]==texts[i]
            chart[i]=''.join(v[a]for a in z['arms'][k])
        clean=np.array([s[0]for s in chart]).reshape(-1,4)
        strong=(clean=='S').all(1)
        win=(phrases(k)[2]['full'][0].reshape(-1,4)>0).all(1)
        a=np.array([list(chart[i])for i in test]).T
        intact=a[0]=='S'
        def group(keep):
            ok=intact&keep
            swapped=ok&(a[1]=='W');joint=ok&(a[3]=='W')
            x={'n':int(keep.sum()),'supported':int(ok.sum()),'counts':{},'fromS':{}}
            for col,name in zip(a,A):
                x['counts'][name]=dict(Counter(col[keep].tolist()))
                x['fromS'][name]=dict(Counter(col[ok].tolist()))
            for name,dam,idx in [('swap',swapped,1),('joint',joint,3)]:
                nf=int(dam.reshape(-1,2).any(-1).sum())
                count=int(dam.sum())
                restored=int((dam&(a[4]=='S')).sum())
                added=int((ok&(a[idx]!='W')&(a[4]=='W')).sum())
                x[name]=dict(n=count,families=nf,restored=restored,added=added,
                   passed=nf>=3 and restored*2>=count and not added)
            return x
        r=dict(chart=chart,strong=np.where(strong)[0].tolist(),nPositive=int(win.sum()),both=int((win&strong).sum()),
           all=group(np.ones(len(test),bool)),strict=group(np.repeat(strong,2)),strongMeasures=measures(phrases(k)[2]['full'],test,strong))
        print(k,'strong',len(r['strong']),'both',r['both'],'W',r['all']['swap'],r['all']['joint'],'qualified',r['strict']['swap'],r['strict']['joint'])
        allresults[k]=r
    write(R/'review.json',allresults)
