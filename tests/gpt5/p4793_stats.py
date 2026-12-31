"""Read back the intervention and score natural completions. Semantic errors require manual review."""
from p4793_panel import *
import json,csv,math
def save(p,x):
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in x for k in row)))
        w.writeheader();w.writerows(x)
def category(r):
    if r['stop']=='limit':return 'limit'
    z=r['text']
    if hit(z,'not never'.split()):return 'negative'
    d=[k for k,v in wordkeys.items() if verbs[k]==r['action']and hit(z,v)]
    if len(d)==1:return 'kept'if d[0]==r['detail']else 'other'
    return 'multiple' if d else 'unknown'
def paired(a,b):
    v=sum(x and not y for x,y in zip(a,b));u=sum(y and not x for x,y in zip(a,b));n=u+v
    return dict(only=v,reverse=u,p=min(1.,2*sum(math.comb(n,j)for j in range(min(u,v)+1))/2**n))
def process():
    check_write(R,1<<30);verify(R/'lock.json')
    for part in ('test','base'):
        for name,h in read(R/part/'done.json').items():assert sha(R/part/name)==h
    atlas.mkdir(exist_ok=True,parents=True)
    spec=read(R/'test.json');b=read(R/'base/outputs.json');tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    rs=read(R/'test/outputs.json');B={i:{}for i in spec['receivers']};records=[]
    for r in rs:
        assert tok.decode(r['tokens'],skip_special_tokens=True)==r['text']
        i=r['seq'];k=r['arm'];base=b[i];j=base['at'];a=r['applied'];assert j>=1
        assert len(a)==1+int(len(r['tokens'])>j)
        for x in a:
            t=x['step'];assert (x['margin']>=-1e-4 if x['target']==r['tokens'][t] else x['margin']<=1e-4)
            assert x['matchedHistory']==(r['tokens'][:t]==base['tokens'][:t])
        q=spec['cases'][str(i)]
        rec=dict(seq=i,form=r['form'],primary=q['primary'],matched=q['match'],echo=r['echo'],legacy=r['legacy'],name=r['name'],action=r['action'],detail=r['detail'],at=j,arm=k,
            Aflip=r['tokens'][0]!=base['tokens'][0],Dmatched=len(a)>1 and a[1]['matchedHistory'],
            Dflip=len(a)>1 and a[1]['matchedHistory'] and r['tokens'][j]!=base['tokens'][j],
            marginA=a[0]['margin'],marginD=a[1]['margin']if len(a)>1 else None,category=category(r),stop=r['stop'],exact=r['text']==base['text']and r['stop']!='limit',
            prompt=r['prompt'],natural=base['text'],generated=r['text'],same=b[q['s']]['name'],other=b[q['o']]['name'])
        B[i][k]=rec;records.append({**rec,'trace':r})
    assert len(rs)==len(B)*len(spec['arms'])
    bad=[i for i,g in B.items()if not g['natural']['exact']]
    valid=[i for i in B if i not in bad]
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for rec in records:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    save(atlas/'responses.csv',[v for i in valid for v in B[i].values()])
    subsets={'all':valid,'primary':[i for i in valid if B[i]['natural']['primary']],'match':[i for i in valid if B[i]['natural']['matched']],
             'newNoEcho':[i for i in valid if not b[i]['legacy'] and not b[i]['echo']],'dual':[i for i in valid if not i%2 and i+1 in valid]}
    for a in actions:subsets[a]=[i for i in valid if b[i]['action']==a]
    for f in range(2):subsets[str(f)]=[i for i in valid if i%2==f]
    stats=[];tests={};compare=[];rescues=[]
    for key,v in subsets.items():
        if not v:continue
        for k in spec['arms']:
            t=[B[i][k]for i in v]
            s=dict(scope=key,arm=k,n=len(v),names=len({b[i]['name']for i in v}),Aflip=sum(x['Aflip']for x in t),Dmatched=sum(x['Dmatched']for x in t),Dflip=sum(x['Dflip']for x in t),changes=sum(not x['exact']and x['stop']!='limit'for x in t))
            for cat in ['kept','unknown','other','multiple','limit','negative']:s[cat]=sum(x['category']==cat for x in t)
            for site in ['A','D']:
                d=[B[i][k]['margin'+site]-B[i]['natural']['margin'+site]for i in v if site=='A'or B[i][k]['Dmatched']]
                if d:s[site+'mean']=float(np.mean(d));s[site+'med']=float(np.median(d))
            stats.append(s)
        for k in ['A','D','AD']:
            t=[i for i in v if not B[i][k]['exact'] and B[i][k]['stop']!='limit']
            same=[B[i]['same'+k]['exact']for i in t];other=[B[i]['other'+k]['exact']for i in t]
            rescues.append(dict(scope=key,arm=k,n=len(t),same=sum(same),other=sum(other),**paired(same,other)))
        tests[key]={}
        for k in ['A','D']:
            def outcome(row):return row['Aflip']if k=='A'else row['category']=='other'
            tests[key][k]=paired([outcome(B[i][k])for i in v],[outcome(B[i]['control'+k])for i in v])
    for i in valid:
        g=B[i];r=g['natural']
        if all(g[k]['exact']for k in ('A','D','AD')):continue
        compare.append(dict(seq=i,name=b[i]['name'],v=b[i]['detail'],match=r['matched'],**{k:g[k]['generated']for k in g}))
    save(atlas/'contrasts.csv',compare);save(atlas/'counts.csv',stats);save(atlas/'rescue.csv',rescues)
    dual=subsets['dual']
    data=dict(natural=len(b),limit=sum(x['stop']=='limit'for x in b),passNatural=dict(collections.Counter(r['role']for r in b if r['at']>0)),cases=len(rs),replayFailed=bad,paired=tests,
        double={k:{metric:sum(B[i][k][metric] and B[i+1][k][metric]for i in dual)for metric in ['Aflip','Dflip']}for k in ('A','D','AD')},
        counts=stats,rescue=rescues)
    write(R/'analysis.json',data)
    print(data['passNatural'],len(valid),len(dual),bad,tests.get('primary'),data['double'])
    for x in stats[:15]:print(*(x[f]for f in ['arm','n','Aflip','Dmatched','Dflip','changes','kept','other','limit']),round(x['Amean'],3),round(x.get('Dmean',0),3))
    print(rescues[:3])
if __name__=='__main__':process()
