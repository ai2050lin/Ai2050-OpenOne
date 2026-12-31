"""Read only complete trajectories. One paired unit per prespecified object."""
from p4787_judge import *
from scipy.stats import binomtest
from pathlib import Path
import csv
atlas=ROOT/'research/gpt5/native_atlas/p4787'
rows=read(R/'panel.json')
tasks=['颜色','类别','用途']
test=[r['id']for r in rows if r['split']=='test']
primary=list({rows[i]['sid']:i for i in reversed(test)}.values())[::-1]
def output(tag):
    p=R/tag;d=read(p/'outputs.json')
    for f,h in read(p/'done.json').items():assert sha(p/f)==h
    assert sha(p/'lock.npz')==read(p/'lock.json')['sha']
    assert sha(R/'seal.json')==read(p/'plan.json')['seal']
    for k,v in enumerate(d):
        r=rows[v['row']]
        v.update(id=k,label=judge(r,v),values=hits(v['text'],r['task']),prompt=r['texts'][v['seq']%2])
    return d
def table(d):
    grid={}
    for a in d:
        k=a['row'];arm=a['arm']if a['seq']%2 else 'first'
        assert arm not in grid.setdefault(k,{})
        grid[k][arm]=a
    return grid
def ok(g,i):return all(g[i][k]['label']=='target' for k in ['first','natural'])
def compare(g,ix):
    q=[i for i in ix if ok(g,i)]
    a={k:[i for i in q if g[i][k]['label']=='alternate'] for k in arms if k!='alias'}
    off=set(a['off']);equal=set(a['equal']);b=len(off-equal);c=len(equal-off)
    p=binomtest(b,b+c).pvalue if b+c else 1.
    def count(k):return dict(collections.Counter(g[i][k]['label']for i in q))
    def restored(k):return [i for i in sorted(off) if g[i][k]['label']=='target']
    def delta(i,k):return g[i]['natural']['tokens'][0]!=g[i][k]['tokens'][0]
    def stats(k):
        changed=[i for i in q if delta(i,k)]
        text=[i for i in q if g[i][k]['text'].strip()!=g[i]['natural']['text'].strip()]
        return dict(n=len(changed),same=sum(g[i][k]['label']=='target'for i in changed),alt=sum(g[i][k]['label']=='alternate'for i in changed),
                    changedText=len(text),sameTextMeaning=sum(g[i][k]['label']=='target'for i in text),late=sum(not delta(i,k)for i in a[k]))
    adj=.05/(3 if ix==primary else 9)
    pw=achieved_power(len(q),.15,.2,adj)
    return dict(total=len(ix),q=len(q),eligible=q,raw={k:dict(collections.Counter(g[i][k]['label']for i in ix))for k in ['first','natural']},
        arms={k:count(k) for k in a},wrong=a,restored={k:restored(k)for k in ['rephrase','same','other','equal','promptOnly']},
        change={k:stats(k)for k in a},b=b,c=c,p=p,power=pw,passed=bool(pw>=.8 and p<adj and b-c>=.05*len(q)))
def contrasts(g):
    # Explicit analyst-side pairs. Do not count all pairwise combinations as independent.
    diff=[];same=[];cross=[];alias=[];matched=[]
    clean=lambda i:g[i]['natural']
    good=[i for i in test if ok(g,i)]
    for i in good:
        r=rows[i];f=g[i]['first'];t=clean(i)
        if f['text'].strip()!=t['text'].strip():same.append([i,f['id'],t['id']])
        pool=[j for j in good if j!=i and rows[j]['task']==r['task'] and rows[j]['value']!=r['value'] and clean(j)['tokens'][0]==t['tokens'][0]]
        if pool:diff.append([i,pool[0]])
        for j in good:
            if j>i and rows[j]['sid']==r['sid']:cross.append([i,j])
        if ok(g,r['same']):matched.append([i,r['same']])
        if r['alias']!=-1 and ok(g,r['alias']) and ok(g,r['same']):alias.append([i,r['alias'],r['same']])
    return dict(sameValueRephrased=same,sameFirstDifferentValue=diff,sameObjectDifferentAttr=cross,differentObjectSameValue=matched,alias=alias)
def summary(tag):
    d=output(tag);g=table(d);p=R/tag
    assert len(primary)==242 and len(test)==289
    sm=dict(primary=compare(g,primary),all=compare(g,test),by=[compare(g,[i for i in test if rows[i]['task']==a])for a in range(3)],pairs=contrasts(g),
            stop=dict(collections.Counter(v['stop']for v in d)),n=len(d))
    write(p/'stats.json',sm)
    print(tag,sm['stop'],{k:len(v)for k,v in sm['pairs'].items()},flush=True)
    for k in [sm['primary'],sm['all'],*sm['by']]:
        print(k['total'],k['q'],k['b'],k['c'],k['wrong']['off'],k['change']['off'],k['arms']['off'])
    return sm,d
if __name__=='__main__':
    if len(sys.argv)>1:summary(sys.argv[1])
    else:
        v={}
        with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
            for tag in MODELS:
                sm,d=summary(tag);v[tag]=sm
                for r in d:print(json.dumps(dict(model=tag,**r),ensure_ascii=False),file=f)
        write(R/'common.json',dict(eligible=sorted(set.intersection(*(set(s['all']['eligible']) for s in v.values())))))
