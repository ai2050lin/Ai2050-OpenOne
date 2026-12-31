"""Measure conditional color facts at the emitted color slot, including rerouted free suffixes."""
from p4795_atlas import *
tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
def classify(text,stop,c):
    vs=colors(text)
    if stop=='limit':return 'limit'
    if not vs:return 'missing'
    if len(vs)>1 or re.search(r'\b(?:not|varies|depend\w*|variety|various|sometimes)\b',text,re.I):return 'unclear'
    return 'held' if vs==[c]else 'other'
def delta(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b).clip(1e-8))
def assemble(stage):
    v=verified(stage);d=read(R/'test.json');b=verified('base');c=d['cases'];assert len(d['rows'])==len(v)
    h=np.load(R/stage/'trace.npz')
    allz=h['cells'];m=h['mass'];heads=h['head'];dose=h['dose']
    split=len(v)
    if (R/'extra/done.json').exists():
        a=read(R/'extra.json');w=verified('extra');z=np.load(R/'extra/trace.npz')
        assert d['seq']==a['seq']and d['route']==a['route']
        for i,x in enumerate(a['cases']):
            assert {**x,'arms':c[i]['arms']}==c[i]
            c[i]['arms'].extend(['repeat']+x['arms'][1:])
        v=v+w;d['rows']+=a['rows']
        allz,m,heads,dose=(np.concatenate([h[k],z[k]])for k in ['cells','mass','head','dose'])
    g={i:{}for i in range(len(c))};records=[];nodes=[];audit=[]
    for j,x in enumerate(v):
        assert all(d['rows'][j][k]==x[k]for k in ['case','seq','arm'])
        i=x['case'];k=x['arm'];r=c[i];a=b[x['seq']];ds=b[x['donor']];nm=a['name']
        if j>=split and k=='natural':k='repeat'
        hist=a['tokens'][:max(0,a['at'])];ans=tok.decode(hist+x['tokens']);assert tok.decode(x['tokens'])==x['text']
        assert (x['tokens'][0]==x['target'])==(x['margin']>=0) or abs(x['margin'])<.001
        assert x['target']==r['expected'][0]
        assert abs(x['margin']-(x['score']-(x['rival'][0][1]if x['target']==x['tokens'][0] else x['logit'][0])))<.01
        exact=r['expected']==x['tokens'];kind=a['task']=='kind';out=classify(ans,x['stop'],r['label'])if not kind else 'category'
        y=colors(ans);v0=colors(ds['text']);ix=d['route']['heads']
        u=dict(row=j,case=i,seq=x['seq'],scope=r['scope'],first=r['first'],name=nm,entity=r['entity'],slot=a['slot'],form=a['form'],
           prompt=a['prompt'],task=a['task'],color=r['label'],pos=len(d['seq'][x['seq']])-1,history=tok.decode(hist),arm=k,donor=ds['entity'],donorSeq=x['donor'],donorWord=ds['text'],
           natural=a['text'],answer=ans,category=out,exact=exact,complete=x['stop']!='limit',flip=x['tokens'][0]!=x['target'],target=tok.decode([x['target']]),winner=tok.decode(x['tokens'][:1]),rival=tok.decode([x['competitor']]),
           score=x['score'],second=x['score']-x['margin'],margin=x['margin'],toDonor=(out=='other'and y==v0),headMass=heads[j,4].item(),
           writeNorm=heads[j,0].item(),controlNorm=heads[j,1].item(),headChange=heads[j,3].item(),unitNorm=dose[j,0].item(),unitChange=dose[j,1].item(),
           **{'H'+str(a1):float(m[j,a1])for a1 in ix})
        z=allz[j];start=g[i]['natural']['row']if k!='natural'else j
        u.update({l+'Shift':delta(z[t],allz[start,t]) for t,l in enumerate(['gate','up','z'])})
        u['marginChange']=u['margin']-(g[i]['natural']['margin'] if k!='natural' else u['margin'])
        if k in ('natural','cut','match','foreign','foreignCut','erase','slot'):
            for n,num in enumerate(groups[r['label']]['units']):
                nodes.append(dict(case=i,seq=x['seq'],entity=r['entity'],form=a['form'],arm=k,block=36,unit=num,gate=z[0,n],up=z[1,n],z=z[2,n],dz=z[2,n]-allz[start,2,n]))
        assert k not in g[i];g[i][k]=u;records.append(u)
    for i,r in enumerate(c):
        assert list(g[i])==r['arms']
        if 'repeat'in g[i]:assert g[i]['natural']['answer']==g[i]['repeat']['answer']
        for u in g[i].values():u.update(replay=g[i]['natural']['exact'])
        if not g[i]['natural']['exact']:audit.append(i)
    print('replay',len(c),audit[:12])
    save(atlas/'responses.csv',records);save(atlas/'nodes.csv',nodes)
    save(atlas/'review.csv',[r for r in records if not r['exact']])
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for a in b:f.write(json.dumps(dict(stage='base',trace=a),ensure_ascii=False)+'\n')
        for j,(a,x) in enumerate(zip(records,v)):f.write(json.dumps(dict(stage=stage if j<split else 'extra',trace=x,**a),ensure_ascii=False)+'\n')
    return c,g,audit
def process(stage='route'):
    verify(R/'route.json');c,g,fail=assemble(stage)
    scopes=collections.defaultdict(list)
    for i,h in enumerate(c):
        if i in fail:continue
        k=h['scope'];scopes[k].append(i)
        if not k.startswith('kind_'):
            scopes[k+('1'if h['first']else '2')].append(i)
            if k=='other'and h['label']in ('red','yellow','orange','green'):scopes['other4'].append(i)
    stats=[];rescue=[];tests=[];chain=[];pairedforms=[]
    for name,ii in scopes.items():
        for a in dict.fromkeys(a for i in ii for a in g[i]):
            ys=[g[i][a]for i in ii if a in g[i]]
            stat=dict(scope=name,arm=a,n=len(ys),names=len(set(y['name']for y in ys)),flip=sum(y['flip']for y in ys),
                changed=sum(not y['exact']for y in ys),toDonor=sum(y['toDonor']for y in ys),**{k:sum(y['category']==k for y in ys)for k in ['held','other','unclear','missing','limit']},
                **{k:float(np.mean([y[k]for y in ys]))for k in ['headMass','writeNorm','unitNorm','margin','marginChange','gateShift','upShift','zShift']})
            stats.append(stat)
        if name.startswith('kind_'):continue
        for a,b in [('cut','match'),('zOff','zCtrl'),('foreign','same'),('foreign','foreignCut'),('erase','eraseZ'),('foreign','foreignZ')]:
            ids=[i for i in ii if a in g[i] and b in g[i]]
            if ids:tests.append(dict(scope=name,arm=a,ctrl=b,n=len(ids),**paired(*[[g[i][k]['category']!='held'for i in ids]for k in (a,b)])))
        for a,k in [('cut','headBack'),('zOff','zBack'),('zOff','zSame'),('zOff','zOther'),('erase','eraseZ'),('foreign','foreignZ'),('cut','cutZ'),('erase','only'),('erase','onlyCtrl'),('erase','wideBack')]:
            sel=[i for i in ii if k in g[i] and not g[i][a]['exact']and g[i][a]['complete']]
            lost=[i for i in sel if g[i][a]['category']=='other']
            rescue.append(dict(scope=name,arm=a,source=k,changed=len(sel),exact=sum(g[i][k]['exact']for i in sel),
                 colorSwitched=len(lost),held=sum(g[i][k]['category']=='held'for i in lost),newOther=sum(g[i][a]['category']=='held'and g[i][k]['category']=='other'for i in ii if k in g[i])))
        if name in ['parts','fruit','other','diagnostic']:
            for i in ii:
                d=g[i]
                for a in ['foreign','slot']:
                    if a not in d:continue
                    m=lambda k:d[k]['margin']
                    dm=m(a)-m('natural');dc=m(a+'Cut')-m('cut')
                    chain.append(dict(scope=name,case=i,id=c[i]['seq'],entity=c[i]['entity'],first=c[i]['first'],route=a,
                       donor=d[a]['donor'],effect=dm,blocked=dc,weaker=dc>dm,correctDirection=dm<0,attenuation=dc-dm,
                       natural=d['natural']['answer'],swap=d[a]['answer'],cut=d['cut']['answer'],swapCut=d[a+'Cut']['answer']))
            for i in ii:
                if not c[i]['first']:continue
                j=next((j for j in ii if c[i]['entity']==c[j]['entity']and j!=i),None)
                if j is None:continue
                for a in g[i]:
                    if a in g[j]:
                        ys=[g[z][a]for z in [i,j]]
                        pairedforms.append(dict(scope=name,entity=c[i]['entity'],arm=a,switched=sum(x['category']=='other'for x in ys),
                         bothFollow=all(x['toDonor']for x in ys),bothLower=all(x['marginChange']<0 for x in ys),left=ys[0]['answer'],right=ys[1]['answer']))
    for k,rows in [('counts',stats),('rescue',rescue),('paired',tests),('cross',chain),('twoForms',pairedforms)]:save(atlas/(k+'.csv'),rows)
    write(R/'stats.json',dict(fail=fail,counts=stats,paired=tests,rescue=rescue))
    for row in stats:
        if row['scope']in ('fruit','other','kind_fruit'):print(row['scope'],row['arm'],*[row[k]for k in ('n','flip','changed','held','other','toDonor','limit')],round(row['marginChange'],3))
if __name__=='__main__':process()
