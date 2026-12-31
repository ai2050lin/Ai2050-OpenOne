"""Join locked judgments to interventions. W means the paired sense only."""
from p4759_blind import *
from collections import Counter
def review(labels):
    tasks=read(R/'snippets.json')
    assert len(labels)==len(tasks)==128
    for r,a in zip(tasks,labels):
        assert set(a)<=set('SWUGO')and len(a)==len(r['candidates']),(r['j'],a,r)
    write(R/'judged.json',[dict(**r,labels=a)for r,a in zip(tasks,labels)])
    decode=read(R/'assignment.json')
    rows=prompts()
    results={}
    for k in MODELS:
        texts=fragments(k)
        chart=np.full((128,5),'?')
        exact=np.zeros_like(chart,dtype=bool)
        for r,lab in zip(tasks,labels):
            m=decode[str(r['j'])];idx=m['idx']
            row=rows[T+test[idx]]
            assert(row['word'],row['scene'])==(r['word'],r['scene'])
            for t,ii in enumerate(m['map'][k]):
                s=r['candidates'][ii];assert s==texts[t,idx]
                chart[idx,t]=lab[ii]
                exact[idx,t]=s.lower().rstrip('.') in [x.strip().lower().rstrip('.')for x in row['defs'][:2]]
        assert '?'not in chart
        good=chart[:,0]=='S';lost=good&(chart[:,1]=='W')
        arms={}
        for t,u in enumerate(freeArms):
            col=chart[:,t]
            arms[A[u]]=dict(count=dict(Counter(col.tolist())),exact=int((exact[:,t]&(col=='S')).sum()),
                restored=int((lost&(col=='S')).sum()),new=int(((col=='W')&(chart[:,1]!='W')).sum()),
                change=int((texts[t]!=texts[0]).sum()),sameSense=int((good&(col=='S')&(texts[t]!=texts[0])).sum()),
                unresolved=int((good&np.isin(col,['U','G'])).sum()),other=int((good&(col=='O')).sum()))
        n=int(lost.sum());nf=int(lost.reshape(32,4).any(1).sum())
        r=arms['four']['restored']
        passed=nf>=3 and r*2>=n and r>max(arms['single']['restored'],arms['random']['restored'])and arms['four']['new']==0
        results[k]=dict(arms=arms,passed=passed,n=n,nf=nf,idx=np.where(lost)[0].tolist(),chart=chart.tolist())
        print(k,n,nf,arms['clean'],arms['flip'],passed)
    write(R/'review.json',results)
