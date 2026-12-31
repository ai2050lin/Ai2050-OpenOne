"""P4799. First-step interventions, free answer and active controls."""
from p4799_lock import *
from scipy.stats import binomtest
def table(name,rows):save(atlas/(name+'.csv'),rows)
def prepare_stats():
    verify(R/'lock.json')
    d=read(R/'test.json');b=checked('base');v=checked('route')
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    g=collections.defaultdict(dict);rs=[]
    with (R/'case_results.jsonl').open('w',encoding='utf8') as f:
        for x in b:f.write(json.dumps(dict(stage='base',trace=x),ensure_ascii=False)+'\n')
        for idx,x in enumerate(v):
            c=x['case'];i=x['seq'];a=d['rows'][i];arm=x['arm'];info=d['info'][c]
            key=arm[-2:] if arm[-2:]in ('ss','sd','ds','dd')else None
            donor=info[key]if key else i^1 if 'wrong'in arm.lower()else None
            r=b[donor] if donor!=None else {}
            col,_,state=parse(x['text'],x['stop']);one=col[0] if state=='single'else None
            if arm=='natural':assert x['tokens']==b[i]['tokens']
            m=x['margin']
            y=dict(**a,idx=idx,case=c,arm=arm,distinct=a['label']!=b[i^1]['label'],matched=info['matched'],complete=info['complete'],unseen=info['unseen'],
                   donor=donor,source=r.get('name'),donorColor=r.get('label'),answer=x['text'],state=state,held=one==a['label'],strict=eligible(dict(x,state=state,colors=col,label=a['label'],at=0 if parse(x['lead'],'')[0] else -1)),
                   exact=x['tokens']==b[i]['tokens'],color=one,transfer=one!=None and one!=a['label'] and one==r.get('label'),
                   target=tok.decode([x['target']]),rival=tok.decode([x['competitor']]),score=x['score'],opponent=x['score']-m,margin=m,dm=m-g[c].get('natural',{'margin':m})['margin'])
            g[c][arm]=y;rs.append(y)
            f.write(json.dumps(dict(stage='route',trace=x,**y),ensure_ascii=False)+'\n')
    return d,b,v,g,rs
def avg(x):return float(np.mean(x)) if len(x)else None
def score(g,cs,arm,base='off'):
    cs=[c for c in cs if arm in g[c]]
    y=[g[c][arm]for c in cs];inj=[c for c in cs if not g[c][base]['held']]
    return dict(n=len(y),lost=sum(not a['held']for a in y),strictLost=sum(not a['strict']for a in y),textChange=sum(not a['exact']for a in y),transfer=sum(a['transfer'] for a in y),
                hurt=len(inj),saved=sum(g[c][arm]['held']for c in inj),newLoss=sum(not g[c][arm]['held']and g[c][base]['held']for c in cs),
                dm=avg([a['dm']for a in y]),mad=avg([abs(a['dm'])for a in y]))
def groups(g):
    sets=collections.defaultdict(list)
    for c,a in g.items():
        x=a['natural'];fresh=x['split']!='discovery'
        sets['all'].append(c);sets[x['split']].append(c)
        if not fresh:continue
        sets['new'].append(c);sets['different'if x['distinct']else 'same'].append(c)
        if x['unseen']:sets['unseen'].append(c)
        if x['distinct']:
            if x['matched']:sets['matched'].append(c)
            if x['complete']:sets['complete'].append(c)
            if x['unseen'] and x['matched']and not a['off']['held'] and x['family']not in [g[k]['natural']['family'] for k in sets['primary']]:sets['primary'].append(c)
    sets['primary']
    return dict(sets)
def contrast(g,cs,l,r,inj=None):
    a=[(g[c][l]['held'],g[c][r]['held'])for c in cs if l in g[c] and r in g[c]and (inj is None or not g[c][inj]['held'])]
    win=sum(x>y for x,y in a);loss=sum(x<y for x,y in a)
    return dict(n=len(a),left=l,right=r,injury=inj,win=win,loss=loss,net=(win-loss)/len(a) if a else None,p=binomtest(win,win+loss).pvalue if win+loss else 1.)
def main():
    atlas.mkdir(exist_ok=True,parents=True);d,b,v,g,rs=prepare_stats();gs=groups(g)
    t=np.load(R/'route/trace.npz');nodes=t['nodes36'];arms=list(dict.fromkeys(x['arm']for x in rs))
    def take(cs,k):return [g[c][k]['idx'] for c in cs if k in g[c]]
    table('responses',rs)
    table('pairs',[dict(**a['natural'],**{k:z for k,z in d['info'][c].items() if k in ('ss','sd','ds','dd')}) for c,a in g.items()])
    s={key:{k:score(g,cs,k)for k in arms}for key,cs in gs.items()}
    table('effects',[dict(panel=key,arm=k,**v0)for key,x in s.items() for k,v0 in x.items()])
    comps=[]
    for key,cs in gs.items():
        for l,r in [('ss','sd'),('ds','dd'),('ss','ds'),('wrong','mean'),('wrongGate','wrongUp'),('rawss','rawsd'),('off','active'),('noTop','noCtrl'),('topOnly','ctrlOnly'),('topVss','topVsd'),('intactVss','intactVsd')]:
            for base in [None,'noName'if l.startswith('top')else 'off']:
                comps.append(dict(panel=key,**contrast(g,cs,l,r,base)))
    table('contrasts',comps)
    chain=[]
    for key,cs in gs.items():
        for inj,arms0 in [('noName',['topOnly','ctrlOnly','topOnlyOff','noNameFix','topVss','topVsd']),('noTop',['noTopFix','noTopWrong']),('off',['mean','wrong','ss','sd','replay'])]:
            for arm in arms0:chain.append(dict(panel=key,injury=inj,arm=arm,**score(g,cs,arm,inj)))
    table('chain',chain)
    ns=[];hh=[]
    for key in ('different','same','discovery','unseen'):
        cs=gs[key];ni=take(cs,'natural')
        for i,num in enumerate(d['groups']['36']['sel']):
            r=dict(panel=key,unit=num,group=next(k for k,w in d['groups36']['sets'].items()if i in w),**{k:q[i]for k,q in d['groups36'].items()if k!='sets'},**score(g,cs,'unit'+str(i)))
            for arm in ('noTop','noCtrl','noName','topOnly','ctrlOnly','intactVss','intactVsd'):
                active=[c for c in cs if arm in g[c]]
                for j,tag in enumerate(['Gate','Up','Z']):
                    delta=nodes[take(active,arm),j,i]-nodes[take(active,'natural'),j,i]
                    r[arm+tag]=avg(abs(delta))
            ns.append(r)
        for j,team in d['heads'].items():
            h=t['heads'+j];i=team['sel'];u=team['ctrl']
            hh.append(dict(panel=key,block=j,head=i,control=u,proxy=team['score'][i],controlProxy=team['score'][u],mass=avg(h[ni,0]),writeNorm=avg(h[ni,1]),controlDelta=avg(h[take(cs,'noCtrl'),3]),pickDelta=avg(h[take(cs,'noTop'),2])))
    table('neurons',ns);table('heads',hh)
    checks={k:float(t[k])for k in ('attention','equal','gateErr')}
    obj=dict(run='P4799/GLM',checks=checks,n=len(b),eligible=len(d['eligible']),selected=len(d['pairs']),nroute=len(v),groups=gs,scores=s,
             primary=next(x for x in comps if x['panel']=='primary'and x['left']=='ss' and x['right']=='sd' and x['injury']=='off'))
    write(R/'stats.json',obj);print(checks,obj['primary'],{k:len(x)for k,x in gs.items()})
if __name__=='__main__':main()
