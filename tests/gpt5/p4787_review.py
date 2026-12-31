"""Descriptive secondary accounting. Keep unresolved cases separate from replacement by an alternate."""
from p4787_stats import *
def review(tag):
    data=output(tag);g=table(data);p=R/tag
    rec=read(p/'stats.json')
    ix=rec['all']['eligible'];ms=rec['primary']['eligible']
    cases=[];tab=[]
    def sample(i,k):
        r=rows[i];x=g[i][k]
        donor=data[x['source']]if 'source'in x else None
        return dict(row=i,arm=k,attribute=tasks[r['task']],name=r['name'],value=r['value'],actual=g[i]['natural']['text'].strip(),
          result=x['text'].strip(),decision=x['label'],values=x['values'],stop=x['stop'],donorRow=donor['row']if donor else None,donorValue=rows[donor['row']]['value']if donor else None,
          donorQualified=ok(g,donor['row'])if donor else None,sameFirst=x['tokens'][0]==g[i]['natural']['tokens'][0])
    for i in ix:
        for k in g[i]:
            if k in ('first','natural'):continue
            u=sample(i,k)
            if u['decision']!='target':cases.append(u)
    def mat(group):
        ctr=collections.Counter((g[i]['off']['label'],g[i]['equal']['label'])for i in group)
        clean=[i for i in group if all(g[i][k]['label']in ('target','alternate')for k in ('off','equal'))]
        return dict(n=len(group),fullyScored=len(clean),joint=[dict(remove=k,control=v,n=n)for (k,v),n in sorted(ctr.items())])
    for k in ['rephrase','same','other','alias']:
        v=[i for i in ix if k in g[i] and ok(g,data[g[i][k]['source']]['row'])]
        w=[i for i in v if g[i]['off']['label']=='alternate']
        def rates(v):
            return dict(n=len(v),labels=dict(collections.Counter(g[i][k]['label']for i in v)),donorTakeover=[i for i in v if g[i][k]['label']=='alternate' and
                rows[data[g[i][k]['source']]['row']]['value']in g[i][k]['values']],sameFirst=sum(g[i]['natural']['tokens'][0]==data[g[i][k]['source']]['tokens'][0]for i in v))
        tab.append(dict(arm=k,valid=rates(v),postLoss=rates(w)))
    cross=[]
    for i,j in rec['pairs']['sameObjectDifferentAttr']:
        a,b=rows[i]['task'],rows[j]['task']
        x,y=(i,j) if (b+1)%3==a else (j,i)
        assert (rows[y]['task']+1)%3==rows[x]['task']
        cross.append(dict(affected=x,protected=y,name=rows[i]['name'],own=g[x]['off']['label'],other=g[y]['protect']['label']))
    write(p/'review.json',dict(otherOutputs=cases,primary=mat(ms),all=mat(ix),donor=tab,within=cross))
    print(tag,'donor',[(r['arm'],r['valid']['n'],r['valid']['donorTakeover'])for r in tab], 'cross',collections.Counter((x['own'],x['other'])for x in cross))
    for u in cases:
        if u['decision']=='alternate' or u['arm']=='off':print(u['arm'],u['row'],u['name'],u['actual'],'->',u['result'],u['decision'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:review(tag)
