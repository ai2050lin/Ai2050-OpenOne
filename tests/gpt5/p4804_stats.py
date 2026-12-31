"""Paired verification for conditional retrieval. Labels do not select the neural elements."""
from p4804_lock import *
from scipy.stats import binomtest
def tab(k):return list(csv.DictReader((atlas/(k+'.csv')).open(encoding='utf-8-sig')))
def metrics(c,r,b,x):
    i=r['seq'];a=b[i];y=b[r['alt']];ok=hit(x,a);ch=hit(x,y);v=r['other']
    dest=hit(b[r['alt']],y)and not hit(a,y)and not hit(y,a)
    return dict(case=c,seq=i,split=a['split'],name=a['name'],kind=a['kind'],value=a['value'],exposed=a['exposed'],arm=x['arm'],natural=a['text'],text=x['text'],stop=x['stop'],
       eligible=r['correct'],ok=ok,origTarget=dest,switch=ch and not ok,
       donorHit=v>=0 and hit(x,b[v])and not ok and not hit(a,b[v]),first=x['tokens'][0]==a['tokens'][0],changed=x['tokens']!=a['tokens'],
       shift=x['margin']-(a['logit'][0]-a['rival'][0][1]))
def paired(x,y):
    a=sum(i and not j for i,j in zip(x,y));b=sum(j and not i for i,j in zip(x,y))
    return dict(n=len(x),plus=a,minus=b,p=binomtest(a,a+b).pvalue if a+b else 1.)
def stats():
    d=read(R/'test.json');b=data('base');cases=d['cases'];index=collections.defaultdict(dict);allr=[]
    with (R/'case_results.jsonl').open('w',encoding='utf8')as fp:
        for x in b:print(json.dumps(dict(stage='base',trace=x,ok=hit(x,x)),ensure_ascii=False),file=fp)
        for part in [0,1]:
            tag='test'+str(part);vv=data(tag)
            for j,x in enumerate(vv):
                c=x['case'];r=metrics(c,cases[c],b,x);index[c][x['arm']]=r
                r.update(stage=tag,idx=j);allr.append(r)
                print(json.dumps(dict(**r,trace=x),ensure_ascii=False),file=fp)
    save(atlas/'answers.csv',allr)
    panels=collections.defaultdict(list)
    for c,t in index.items():
        x=t['natural'];k=x['kind']
        if not x['eligible']:continue
        if x['split']=='T':
            panels['T'].append(c);panels[k].append(c)
            if not x['exposed']:panels['fresh_'+k].append(c)
            if all(hit(b[i],b[i])for i in range(x['seq']//3*3,x['seq']//3*3+3)):panels['triple_'+k].append(c)
            if hit(b[x['seq']-3],b[x['seq']-3])and hit(b[x['seq']-6],b[x['seq']-6]):panels['stable_'+k].append(c)
        else:panels['D'].append(c)
    summary=[];test=[];flow=[];member=[];traces={}
    for part in [0,1]:
        tag='test'+str(part);f=np.load(R/tag/'trace.npz')
        traces[tag]={key:f[key]for key in f.files if key.startswith(('unit2','unit3','mass','edge'))}
    for g,cs in panels.items():
        for k in sorted(set(t['arm']for t in allr)):
            ix=[index[i]for i in cs if k in index[i]]
            if not ix:continue
            t=[r[k]for r in ix];m=[r for r in t if r['origTarget']]
            summary.append(dict(panel=g,arm=k,n=len(t),loss=sum(not x['ok']for x in t),first=sum(not x['first']for x in t),changed=sum(x['changed']for x in t),limit=sum(x['stop']=='limit'for x in t),donor=sum(x['donorHit']for x in t),attrN=len(m),attrShift=sum(x['switch']for x in m),
               meanMarginDelta=np.mean([x['shift']for x in t]),cutLoss=sum(not r['cut']['ok']for r in ix),saved=sum(not r['cut']['ok']and r[k]['ok']for r in ix),new=sum(r['cut']['ok']and not r[k]['ok']for r in ix)))
        for left,right,metric in [('cut','matched','loss'),('dropBoth','unitCtrl','loss'),('state','stateCut','switch'),('query','queryCut','switch'),('other','otherCut','donorHit'),('otherV','peer','donorHit'),('rep','peer','recovered'),('rep','otherV','recovered')]:
            ix=[index[i]for i in cs if left in index[i]and right in index[i]and(metric!='switch'or index[i]['natural']['origTarget'])and(metric!='recovered'or not index[i]['cut']['ok'])]
            def marks(k):return [(not r[k]['ok']if metric=='loss'else r[k]['ok']if metric=='recovered'else r[k][metric])for r in ix]
            test.append(dict(panel=g,comparison=left+'-'+right,metric=metric,x=sum(marks(left)),y=sum(marks(right)),**paired(marks(left),marks(right))))
        if g not in ('T','color','use','category'):continue
        def get(k,arm):
            return np.stack([traces[r['stage']][k][r['idx']]for c in cs for r in [index[c][arm]]])
        for l in ('25','35'):
            key='unit'+l;u=get(key,'natural')[:,:,:64].astype(float);v=get(key,'cut')[:,:,:64].astype(float)
            for j,unit in enumerate(d['units'][l]['ids']):
                diff=v[:,:,j]-u[:,:,j]
                member.append(dict(panel=g,block=l,neuron=unit,rank=j+1,control=d['units'][l]['ctrl'][j],score=d['units'][l]['score'][j],n=len(cs),
                    gate=u[:,0,j].mean(),up=u[:,1,j].mean(),z=u[:,2,j].mean(),change=diff[:,2].mean(),absChange=abs(diff[:,2]).mean(),
                    flip=int((u[:,2,j]*v[:,2,j]<0).sum()),gatePart=abs(diff[:,0]*u[:,1,j]).mean(),upPart=abs(diff[:,1]*u[:,0,j]).mean(),product=abs(diff[:,0]*diff[:,1]).mean()))
            for arm in ('cut','matched','state','stateCut','query','queryCut','drop25','rescue25','rescueG','rescueU','rescueBoth'):
                a=get(key,arm)[:,:,:64].astype(float);err=a-u
                flow.append(dict(panel=g,block=l,arm=arm,n=len(cs),**{name:np.linalg.norm(err[:,j],axis=1).mean()for j,name in enumerate(['gate','up','product','post'])}))
    for k,rows in [('effects',summary),('paired',test),('flow',flow),('members',member)]:save(atlas/(k+'.csv'),rows)
    write(R/'stats.json',dict(panels=panels,base=len(b),test=len(allr),n=len(index),natural=sum(hit(x,x)for x in b),limit=sum(x['stop']=='limit'for x in b),trialLimit=sum(x['stop']=='limit'for x in allr)))
    print(len(allr),{k:len(v)for k,v in panels.items()})
if __name__=='__main__':stats()
