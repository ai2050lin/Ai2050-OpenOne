from p4796_lock import *
from p4795_stats import classify
import json,sys
folder=R.parent
def funnel():
    a=[];natural=[]
    for part,path in [('plain',folder),('short',R)]:
        b,p,q=pair(path)
        for x in b:
            natural.append(dict(stage=part,**{k:x[k]for k in ['seq','name','entity','kind','alias','slot','label','form','prompt','text','stop','at','colors','echo']}))
        for alias in (1,2,3):
            for reverse in (False,True):
                for axis in (0,1):
                    k=[u for u in q if u['alias']==alias and u['reverse']==reverse and u['common']==axis]
                    a.append(dict(stage=part,series=alias,reverse=reverse,common=axis,available=len(set(x['entity']for x in b if x['alias']==alias)),any=len(set(x['root']for x in k)),two=len(set(x['root']for x in k if x['n']>=2)),oneStrict=len(set(x['root']for x in k if x['strict'])),twoStrict=len(set(x['root']for x in k if x['strict']>=2))))
    save(atlas/'funnel.csv',a);save(atlas/'natural.csv',natural)
    return a
def main(stage='route'):
    atlas.mkdir(exist_ok=True,parents=True)
    verify(R/'lock.json');u=funnel();b=verified('base');v=verified(stage);d=read(R/'test.json')
    assert len(v)==len(d['rows'])
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    g=collections.defaultdict(dict);vis=collections.defaultdict(list)
    with np.load(R/stage/'trace.npz')as f:h={k:f[k]for k in f}
    nodes=[];records=[];srcs=[];units=[]
    for layer,team in d['units'].items():
        for shade,unit in team.items():
            for role in ('units','ctrl'):
                for rank,n in enumerate(unit[role]):units.append(dict(layer=layer,shade=shade,role=role,rank=rank+1,id=n))
    save(atlas/'units.csv',units)
    for j,x in enumerate(v):
        i=x['case'];r=d['cases'][i];q=d['pairs'][r['pair']];pairform=q['forms'][r['visit']]
        k=x['arm'];a=b[r['seq']];ds=b[x['donor']];assert all(d['rows'][j][key]==x[key]for key in ('case','seq','arm'))
        assert x['target']==r['expected'][0]and tok.decode(x['tokens'])==x['text']
        assert abs(x['margin']-x['score']+(x['rival'][0][1]if x['target']==x['tokens'][0]else x['logit'][0]))<.01
        answer=tok.decode(a['tokens'][:a['at']]+x['tokens']);result=classify(answer,x['stop'],r['label'])
        ref=j if k=='natural'else g[i]['natural']['row']
        m=dict(row=j,case=i,pair=r['pair'],visit=r['visit'],seq=r['seq'],arm=k,root=q['root'],prompt=a['prompt'],name=a['name'],form=a['form'],slot=a['slot'],common=r['common'],full=r['full'],strict=r['strict'],oneStrict=pairform['strict'],apart=pairform['apart'],equal=pairform['equal'],alias=q['alias'],reverse=q['reverse'],pos=len(d['seq'][r['seq']])-1,donor=ds['name'],donorSeq=ds['seq'],donorAnswer=ds['text'],target=r['label'],original=a['text'],answer=answer,stop=x['stop'],category=result,held=result=='held',exact=x['tokens']==r['expected'],winner=tok.decode(x['tokens'][:1]),token=tok.decode([x['target']]),rival=tok.decode([x['competitor']]),score=x['score'],against=x['score']-x['margin'],margin=x['margin'],mass=float(h['head'][j,4]),norm=float(h['head'][j,0]),change=float(h['head'][j,3]))
        for layer in ('36','38'):
            cells=h['cells'+layer];z=cells[j];initial=cells[ref]
            for ix,key in enumerate(['gate','up','z']):
                m[key+layer]=float(np.linalg.norm(z[ix]-initial[ix])/np.linalg.norm(initial[ix]).clip(1e-12))
            if r['full'] and k in ('natural','erase','only','alias','wrong','onlyCtrl','minus36','plus36'):
                for rank,num in enumerate(d['units'][layer][r['label']]['units']):
                    nodes.append(dict(case=i,seq=r['seq'],slot=a['slot'],name=a['name'],arm=k,layer=layer,unit=num,gate=z[0,rank],up=z[1,rank],z=z[2,rank],dz=z[2,rank]-initial[2,rank]))
        if k in ('natural','only'):
            w=dict(case=i,seq=r['seq'],arm=k,slot=a['slot'],name=a['name'],form=a['form'])
            for head in d['route']['heads']:w['H'+str(head)]=float(h['mass'][j,head])
            for num,key in enumerate(('embed','a0','m0','a8','m8','a14','m14','bias')):
                w[key+'Norm'],w[key+'Share']=h['sources'][j,num].tolist()
            srcs.append(w)
        if k=='natural':vis[r['pair'],r['visit']].append(i)
        g[i][k]=m;records.append(m)
    fail=[i for i,r in g.items()if not r['natural']['exact']]
    for i,y in g.items():
        assert list(y)==d['cases'][i]['arms']
        for a in y.values():a.update(valid=i not in fail)
    save(atlas/'responses.csv',records);save(atlas/'sources.csv',srcs);save(atlas/'nodes.csv',nodes)
    with (folder/'case_results.jsonl').open('w',encoding='utf8')as f:
        for part,path in [('plain',folder),('short',R)]:
            for a in read(path/'base/outputs.json'):f.write(json.dumps(dict(stage=part,trace=a),ensure_ascii=False)+'\n')
        for m,x in zip(records,v):f.write(json.dumps(dict(stage=stage,**m,trace=x),ensure_ascii=False)+'\n')
    tests=[];aggregate=[];individual=[];interaction=[]
    sets=collections.defaultdict(list)
    for (n,t),ix in vis.items():
        assert len(ix)==2
        if any(i in fail for i in ix):continue
        q=d['pairs'][n];a,b1=sorted(ix,key=lambda i:not g[i]['natural']['common'])
        z=g[b1]['natural'];assert z['common']==False
        case=dict(pair=n,root=q['root'],wrong=q['wrong'],visit=t,form=z['form'],series=q['alias'],reverse=q['reverse'],common=q['common'],strict=z['strict'],apart=z['apart'],equal=z['equal'],trueName=g[b1]['alias']['donor'],wrongName=g[b1]['wrong']['donor'],colors=q['colors'],foil=q['foil'])
        for k in g[b1]:
            case[k]=g[a][k]['held']and g[b1][k]['held']
            case[k+'Dist']=g[b1][k]['answer']
            case[k+'Common']=g[a][k]['answer']
        individual.append(case)
        scope='rev' if q['reverse']else 'skinDiff'if q['common']==1 else {1:'main',2:'en',3:'latin'}[q['alias']]
        m=[scope+str(t+1)]
        if q['n']>=2:m.append(scope+'twice'+str(t+1))
        if z['strict']:m.append(scope+'strict'+str(t+1))
        if z['equal']:m.append(scope+'equal'+str(t+1))
        if z['full']:
            m.append('all')
            if z['oneStrict']:m.append('clean')
            if g[b1]['erase']['category']=='other':m.append('lossDist')
        for name in m:sets[name].append((a,b1))
    save(atlas/'paired_answers.csv',individual)
    for name,idx in sets.items():
        def both(k):return [g[i][k]['held']and g[j][k]['held'] for i,j in idx]
        for good,bad in [('alias','wrong'),('allAlias','allWrong'),('altControl','wrongControl'),('only','onlyCtrl')]:
            a=both(good);bb=both(bad)
            tests.append(dict(scope=name,n=len(idx),arm=good,ctrl=bad,both=sum(a),control=sum(bb),**paired(a,bb)))
        for role,ii in [('common',[i for i,j in idx]),('dist',[j for i,j in idx]),('both',[i for v1 in idx for i in v1])]:
            for k in g[ii[0]]:
                y=[g[i][k]for i in ii]
                hit=[r for r in y if g[r['case']]['erase']['category']=='other']
                aggregate.append(dict(scope=name,role=role,arm=k,n=len(y),held=sum(r['held']for r in y),other=sum(r['category']=='other'for r in y),sameText=sum(r['exact']for r in y),damage=len(hit),rescue=sum(r['held']for r in hit),exactRescue=sum(r['exact']for r in hit),**{l:float(np.mean([r[l]for r in y]))for l in ('margin','mass','gate36','up36','z36','gate38','up38','z38')}))
            if name=='all':
                for i in ii:
                    if role!='both':continue
                    z=g[i]
                    for first,ref in [('minus','only'),('plus','erase')]:
                        value=lambda k:z[k]['margin']
                        interaction.append(dict(case=i,op=first,seq=z[ref]['seq'],base=value(ref),single36=value(first+'36'),single38=value(first+'38'),joint=value(first+'Both'),interaction=value(first+'Both')-value(first+'36')-value(first+'38')+value(ref)))
    for k,y in [('joint',interaction),('summary',aggregate),('paired',tests)]:save(atlas/(k+'.csv'),y)
    res=dict(fail=fail,records=len(records),cases=len(g),funnel=u,tests=tests,summary=aggregate)
    write(folder/'stats.json',res)
    print('replay fail',fail[:10],'rows',len(v),'cases',len(g))
    for o in tests:
        if o['arm']=='alias':print(*list(o.values()))
    for o in aggregate:
        if o['scope']=='all'and o['role']=='both':print(o['arm'],o['held'],o['other'],o['rescue'],round(o['margin'],3))
if __name__=='__main__':main(*sys.argv[1:])
