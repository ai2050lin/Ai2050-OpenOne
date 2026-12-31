"""Second read from the case ledger, plus descriptive matched-cohort contrasts."""
from p4784_stats import *
from statistics import fmean
def verify():
    D=read(R/'conclusion.json');cases={};y={};hit={};base=[]
    with (R/'case_results.jsonl').open(encoding='utf8')as f:
        for i,line in enumerate(f):
            r=json.loads(line);assert r['row']==i and r['text']==rows[i]['text']
            t=words.index(r['answer']);q=words.index(r['other']);assert t^1==q
            assert r['hit']==(r['baseline']['ids'][0]==tok[t]);base.append(r['hit'])
            c=r['causalResult']
            if c is None or not c['valid']:continue
            assert r['hit']
            cases[i]=r
            y[i]={k:v[t]-v[q]for k,v in zip(c['arms'],c['options'])}
            hit[i]={k:v[0]==tok[t]for k,v in zip(c['arms'],c['top'])}
            assert list(hit[i].values())==c['correct']
    assert len(base)==3200
    for b in D['baseline']:
        s=[i for i in range(3072)if rows[i]['dual']==b['dual']and (rows[i]['policy']==0)==(b['kind']=='word')]
        assert len(s)==b['n'] and sum(base[i]for i in s)==b['ok']
        assert sum(base[i]and base[i+1]for i in s if i%2==0)==b['both']
    count=0
    for label,z in D['groups'].items():
        kind,sub,width=label.split('_')
        s=[i for i,r in cases.items()if (r['policy']==0)==(kind=='word')and r['dual']==int(width=='double')and
          sub in ('all','mixed'if r['pattern']else 'alt','role'if r['mode']else 'letter',topics[2*r['group']])]
        frames=set(i//48 for i in s)
        assert len(s)==z['n'] and len(frames)==z['frames']
        def mean(fn):return fmean(fmean(fn(i)for i in s if i//48==g)for g in frames)
        for arm,b in z['scores'].items():
            assert sum(hit[i][arm]for i in s)==b['hit']
            assert abs(mean(lambda i:y[i][arm])-b['avg'][0])<1e-6
            count+=1
        for comp,u in z['contrasts'].items():
            if comp.endswith('Interaction'):
                arm=comp[:-11]
                val=mean(lambda i:y[i][arm]-y[i]['off8']-y[i-6][arm]+y[i-6]['off8'])
            else:
                x,w=comp.split('_');val=mean(lambda i:y[i][x]-y[i][w])
            assert abs(val-u[0])<1e-6
        for arm,w in z['rescue'].items():
            bad='off8'if arm=='lockPair'else 'offPair'
            assert sum(int(hit[i][arm])-int(hit[i][bad])for i in s)==w['net']
    out=[]
    for wide in [0,1]:
        ix=[i for i in cases if not policy[i]and dual[i]==wide and i+2 in cases and i+4 in cases]
        if not ix:continue
        for arm in ['off8','rot8','opposite8','off24','off27','offPair','wrongPair','rotPair','partnerPair','partnerWrong','partnerRot','lockPair','lockWrong','lockRot']:
            def loss(i):return y[i]['clean']-y[i][arm]
            word=np.array([loss(i)for i in ix]);code=np.array([.5*(loss(i+2)+loss(i+4))for i in ix])
            s=slot[ix];m,l,h=ci(code-word,s)
            out.append(dict(dual=wide,arm=arm,n=len(ix),frames=len(set(s)),word=ci(word,s)[0],code=ci(code,s)[0],difference=m,lo=l,hi=h))
    if out:table('matched.csv',out)
    result=dict(run=run,cases=len(base),usable=len(cases),groups=len(D['groups']),armMeans=count,hash=sha(R/'case_results.jsonl'))
    write(R/'verify.json',result);print(result)
if __name__=='__main__':verify()
