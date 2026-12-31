"""Pair index and readable raw continuations. All contrasts operate across separate forwards."""
from p4787_stats import *
def report(tag):
    d=output(tag);g=table(d);p=R/tag;stats=read(p/'stats.json')
    questions=list(g);pairs=stats['pairs']
    def brief(i,k):
        x=g[i][k];return dict(row=i,case=x['id'],prompt=x['prompt'],reference=rows[i]['value'],output=x['text'],token=x['tokens'][0],stop=x['stop'],label=x['label'])
    docs=[]
    for kind,values in pairs.items():
        for v in values:
            if kind=='sameValueRephrased':a=[brief(v[0],k)for k in ['natural','first']]
            else:a=[brief(j,'natural'if not h or kind in ['sameFirstDifferentValue','sameObjectDifferentAttr']else 'first')for h,j in enumerate(v)]
            docs.append(dict(type=kind,items=a))
    write(p/'contrasts.json',docs)
    raw=[]
    for i in test:
        if not ok(g,i):continue
        r=rows[i]
        for k,x in g[i].items():
            if k in ['first','natural']:continue
            y=g[i]['natural']
            raw.append([tag,i,r['name'],tasks[r['task']],r['value'],k,y['prompt'].replace('\n',' / '),y['text'].strip(),x['text'].strip(),x['stop'],x['label'],x['tokens'][0]==y['tokens'][0],
                        rows[d[x['source']]['row']]['name']if 'source'in x else ''])
    with (p/'changes.csv').open('w',encoding='utf-8-sig',newline='')as h:
        csv.writer(h).writerows([['model','row','object','task','reference','arm','question','natural','actual','stop','decision','sameFirst','donor'],*raw])
    # Natural same expression and a fully paired ablation are distinct.
    changes=[]
    for a in range(3):
        ix=[i for i in test if rows[i]['task']==a and ok(g,i)]
        matched=[i for i in ix if ok(g,rows[i]['same']) and ok(g,rows[i]['other'])]
        loss=[i for i in matched if g[i]['off']['label']=='alternate']
        def summary(u):return dict(n=len(u),rows=u,targets={k:sum(g[i][k]['label']=='target'for i in u)for k in ['off','equal','rephrase','same','other','protect','old','promptOnly']})
        changes.append(dict(attr=a,matched=summary(matched),loss=summary(loss)))
    write(p/'donors.json',changes)
    return changes
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:
        print(tag,[(r['matched']['n'],r['loss']['n'])for r in report(tag)])
