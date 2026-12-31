"""Replay review; coarse quantity, lexical head and referent cue reported separately."""
from p4794_first import *
from p4793_stats import paired,save
import json,csv
tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
def assessrow(h,x):
    ids=h['history']+x['tokens'];text=tk.decode(ids,skip_special_tokens=True)
    v=dict(text=text,tokens=ids,stop=x['stop'],detail=h['detail'],fine=h['fine'])
    a=assess(v,tk)
    return dict(**a,complete=x['stop']!='limit',answer=text,flip=x['tokens'][0]!=h['target'],
                exact=x['tokens']==h['expected'] and x['stop']!='limit',hold=a['category']in ('quantity','specific'),
                margin=x['margin'],score=x['score'],competitor=tk.decode([x['competitor']]),first=tk.decode([x['tokens'][0]]))
def readstage(stage):
    doc=read(R/(stage+'.json'));out=verified(stage)
    groups={i:{} for i in range(len(doc['rows']))}
    for x in out:
        h=doc['rows'][x['seq']];g=groups[x['seq']]
        assert x['arm']not in g and x['text']==tk.decode(x['tokens'],skip_special_tokens=True)
        assert x['early']==h['arms'][x['arm']][0]and x['now']==h['arms'][x['arm']][1]
        assert x['target']==h['target']and len(x['applied'])>=2
        v=assessrow(h,x)
        assert v['margin']<.01 if v['flip']else v['margin']>-.01
        g[x['arm']]=v
    return doc['rows'],out,groups
def compute(stage):
    first=stage=='first'
    b=read(R/'base/outputs.json')
    rows,out,G=readstage(stage)
    valid=[];fail=[];records=[];traces=[];summary={};snaps=[]
    for i,h in enumerate(rows):
        g=G[i];assert set(g)==set(h['arms'])
        key='natural' if stage in ('long','first') or h['tier']=='controlled'else 'hitkeep'
        if g[key]['exact']:valid.append(i)
        else:fail.append(i)
    for x in out:
        i=x['seq'];h=rows[i];arm=x['arm'];v=G[i][arm];ref=G[i]['natural']
        key=next((k for k in x['now']if k in 'svfo'),None)
        source=b[h['sources'][key]]if key else None
        j=dict(row=i,id=h['id'],tier=h.get('tier','first'),replay=i in valid,name=h['name'],form=h['form'],prompt=h['prompt'],
               detail=h['detail'],arm=arm,base=ref['answer'],**v,
               donor=source['name']if source else None,donorAnswer=source['text']if source else None,donorTerm=source['term']if source else None)
        records.append(j);traces.append(dict(**j,trace=x))
    if stage=='long':
        original={(z['seq'],z['arm']):z for z in verified('first')}
        fail=[]
        for z in traces:
            v=z['trace'];old=original[rows[z['row']]['firstRow'],z['arm']]['tokens']
            if v['tokens'][:len(old)]!=old:fail.append(z['row'])
        for z in traces+records:z['replay']=z['row']not in fail
        valid=[i for i in range(len(rows))if i not in fail]
    save(atlas/(stage+'_responses.csv'),records)
    summary.update(cases=len(rows),branches=len(out),fail=fail,limit=sum(x['stop']=='limit'for x in out))
    return b,rows,G,valid,summary,traces
def first_stats():
    atlas.mkdir(exist_ok=True,parents=True)
    b,rows,G,valid,a,traces=compute('first');a['baseline']=collections.Counter(x['category']for x in b)
    strata=collections.defaultdict(list);donors=[];cases=[];grades=[]
    for i in valid:
        r=rows[i];base=b[r['id']];g=G[i];n=g['natural']
        strata['all'].append(i)
        if r['form']==0 and not r['echo']:strata['primary'].append(i)
        if r['qualifier']:
            where='before'if hit(tk.decode(r['history']),r['fine'].split())else 'after'
            strata['specific_'+where].append(i)
        if r['term'] in ('mass','weight'):strata[r['term']].append(i)
        if r['detail']not in ['mass','speed','length','humidity']:strata['strict'].append(i)
        for k,idx in r['sources'].items():
            d=b[idx];arm=dict(s='same',v='vary',o='other',f='differentFact')[k]
            if k=='v':
                typ='formOnly'if d['term']==r['term'] else 'singular' if d['term'].rstrip('s')==r['term'].rstrip('s')else 'voltageAlias' if {r['term'],d['term']}=={'potential difference','voltage'}else 'mixed'
                strata[typ].append(i)
            else:typ=arm
            donors.append(dict(id=r['id'],name=r['name'],type=typ,term=r['term'],answer=base['text'],prompt=r['prompt'],donorID=idx,donor=d['name'],sourcePrompt=d['prompt'],sourceAnswer=d['text'],
                ablated=g['both']['answer'],restore=g[arm]['answer'],sourceTerm=d['term'],matched=g[arm]['exact'],onlyOther=g['other']['exact']))
        if any(not g[k]['exact']for k in ('off36','off38','both'))or 'differentFact'in g or i in strata['voltageAlias']:
            cases.append(dict(id=r['id'],name=r['name'],prompt=r['prompt'],term=r['term'],**{k:x['answer']for k,x in g.items()}))
        for k,x in g.items():
            if k=='natural' or x['exact']:continue
            grades.append(dict(id=r['id'],name=r['name'],arm=k,detail=r['detail'],term=r['term'],afterTerm=x['term'],source=n['answer'],result=x['answer'],old=n['category'],new=x['category'],was=r['qualifier'],now=x['qualifier'],flip=x['flip']))
    for key in ['same','vary','differentFact']:
        strata[key]=[i for i in valid if key in G[i]]
    strata['pairedVariant']=[i for i in strata['voltageAlias'] if 'same'in G[i]]
    stats=[];res=[]
    for key,idx in strata.items():
        for k in ['off36','off38','both','equal','wrong','same','vary','differentFact','other']:
            ys=[i for i in idx if k in G[i]]
            if not ys:continue
            x=[G[i][k]for i in ys]
            stats.append(dict(scope=key,arm=k,n=len(x),names=len({rows[i]['name']for i in ys}),flip=sum(y['flip']for y in x),changed=sum(y['complete']and not y['exact'] for y in x),
                held=sum(y['hold'] for y in x),specific=sum(y['category']=='specific'for y in x),other=sum(y['category']=='other'for y in x),absent=sum(y['category']=='absent'for y in x),
                multi=sum(y['category']=='multiple'for y in x),limit=sum(not y['complete']for y in x),
                margin=float(np.mean([y['margin']-G[i]['natural']['margin']for i,y in zip(ys,x)]))))
            if k in ['same','vary','differentFact','other']:
                damage=[i for i in ys if not G[i]['both']['exact']and G[i]['both']['complete']]
                lost=[i for i in damage if not G[i]['both']['hold']]
                res.append(dict(scope=key,arm=k,n=len(ys),changed=len(damage),exact=sum(G[i][k]['exact']for i in damage),other=sum(G[i]['other']['exact']for i in damage),
                    lost=len(lost),returned=sum(G[i][k]['hold']for i in lost),harm=sum(not G[i][k]['exact'] for i in ys if G[i]['both']['exact'])))
    a['main']=paired(*[[not G[i][k]['hold']for i in strata['primary']]for k in ['both','equal']])
    a['counts']=stats;a['rescue']=res
    for fn,x in [('grade',grades),('counts',stats),('rescue',res),('donors',donors),('contrasts',cases)]:save(atlas/(fn+'.csv'),x)
    write(R/'firstStats.json',a)
    print('first',a['main'],a['fail'])
    for y in stats:
        if y['scope']in ['primary','all','voltageAlias','specific_after'] and y['arm']in ['both','equal','vary','off36','off38','differentFact']:
            print(y['scope'],y['arm'],y['n'],y['flip'],y['changed'],y['held'],y['specific'],y['limit'],round(y['margin'],3))
    print([x for x in res if x['scope']=='all'])
    return traces
if __name__=='__main__':first_stats()
