"""Local row ledger. Null means no matched source. See arms.json for the per-arm order."""
from p4748_panel import *
def ledger(k,file):
    d=R/k;items=read(R/'items.json');n=len(items)
    pairs=np.load(d/'match.npz')['pairs']
    def emit(row):
        file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    for panel,a,sc,rows in [('main',np.load(R/(k+'_rows.npz')),np.load(d/'chain.npz'),read(prev/(k+'.json'))['rows'][:N]),
        ('new',np.load(R/(k+'_alias.npz')),np.load(d/'natural.npz'),read(R/(k+'.json'))['rows'])]:
        y=sc['logits'];top=sc['tokens'];values=sc['values'];e=a['E']
        if panel=='new':
            alt=np.load(d/'identity.npz')
            altY=alt['logits'];altT=alt['tokens'];altV=alt['values']
        for i,r in enumerate(rows):
            out=dict(model=k,panel=panel,index=i,text=r['text'],tokens=r['ids'],namePositions=r['N'],group=r['group'],gold=answers[r['gold']],q=r['q'])
            if panel=='main':
                choice=a['choice'][:,i];ef=e[:,i];sel=y[:,i];t=top[:,i];v=values[:,i]
                valid=[True]*len(choice);exact=a['top'][:,i]
            elif i<2*n:
                choice=[a['caltest'][0,i]];ef=[0];sel=y[:,i];t=top[:,i];v=values[:,i]
                valid=[True];exact=[a['exact'][0,i]]
            else:
                j=i-2*n;idx=j//2;s,w=pairs[idx]
                choice=a['pred'][:,j];ef=e[:,j];sel=altY[:,j];t=altT[:,j];v=altV[:,j];exact=a['top'][:,j]
                valid=[l==0 or (s>=0 and (w>=0 or l not in (4,8))) for l in range(9)]
                out.update(stress=int(s),control=int(w),strict=bool(a['strict'][idx]),pairOK=bool(a['strictPair'][idx]))
            def clean(seq):return [x if ok else None for x,ok in zip(seq,valid)]
            out.update(scores=clean(sel.tolist()),top2=clean(t.tolist()),values=clean(v.tolist()),error=clean([float(u)for u in ef]),
                choice=clean([answers[j]for j in choice]),correct=clean([bool(j==r['gold'])for j in choice]),firstCorrect=clean([bool(u)for u in exact]))
            emit(out)
def cases():
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for k in MODELS:ledger(k,f)
    count=0
    with (R/'case_results.jsonl').open(encoding='utf8')as f:
        for line in f:
            z=json.loads(line)
            assert z['model']==list(MODELS)[count//5616]and z['index']==(count%5616 if count%5616<N else count%5616-N)
            assert z['choice'][0]!=None
            count+=1
    assert count==16848
    print(count,'rows verified')
if __name__=='__main__':cases()
