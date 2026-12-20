"""Same-host readback from immutable artifacts, independently reduce labels and coefficients."""
from p4515_challenge import *
from p4515_named import NAMED
def raw15(scores,q):
    mapping={int(token):inv.HUES[i] for i,ids in enumerate(q['design']['choices']) for token in ids}
    return np.array([mapping.get(int(row[11]),'?') if row[13]>row[14] else '?' for row in scores.reshape(-1,16)])
def coverage15(q):
    items,qs,a,f,y=panels15(q);table=csv14(F15);hues=inv.HUES
    by={};stats=book(F15)['groups']
    for x,h in zip(items,table):
        key=x['code'];need(key==h['case'] and h['ref']==hues[x['gold']],'reference')
        support=x['counts'].values()
        strict=(len(x['sources'])>=2 and not x['clash'] and any(t>=10 and m/t>=.8 for m,t in support)
          and all(m>t/2 for m,t in support))
        need(strict==x['strict'],'strict')
    orig=np.load(RD/'scores.npy');new=np.load(DG/'scores.npy')
    for i,v in enumerate(qs):
        z=orig[v['old']] if v['old']>=0 else new[v['new']]
        need(np.array_equal(z,a.reshape(-1,16)[i]),'rejoin')
    res=raw15(a,q).reshape(-1,4)
    for i,row in enumerate(table):
        need(' '.join(res[i])==row['full'] and (row['stable']=='True')==bool(np.all(res[i]==row['ref'])),'full')
    for label in stats:
        sample=[r for r in table if label in r['labels'].split()]
        true=[r for r in sample if r['stable']=='True'];s=stats[label];need(len(sample)==s['before']['n'] and len(true)==s['after']['n'],'count')
        c=Counter((r['genus'],r['ref'])for r in true)
        mix=Counter(g for g,a in c)
        need(sum(n>1 for n in mix.values())==s['after']['diff'][0] and len(set(g for (g,_),n in c.items()if n>1))==s['after']['same'][0],'paired')
    check=0
    for row in csv14(NAMED):
        key=row['case'].split('_')[0]
        def use(r):
            labels=r['labels'].split()
            return (key=='all' or 'clash' not in labels) and (key=='clean' or ('unasked' if key=='unused' else key) in labels)
        v=[r for r in table if r['genus']==row['genus'] and use(r) and r['family']==row['family']]
        need(len(v)==int(row['n']),'audit stratum')
        # Uniform cyclic shifts have exactly the same marginal expectation as any permutation.
        names=np.array([r['ref'] for r in v]);z=np.array([r['full'].split() for r in v])
        eq(np.mean([(z==np.roll(names,j)[:,None]).all(1).mean() for j in range(len(v))]),float(row['stableExpected']))
        eq((z==names[:,None]).all(1).mean(),float(row['stable']));check+=1
    return dict(n=len(table),full=len(qs),correct=int((f==y[:,None,None]).sum()),shuffled=check)
def history15():
    tab=ref15();hist=[v for v in tab if v['past']];r={}
    for label,select in [('all',hist),('strict',[v for v in hist if v['strict']])]:
        good=[v for v in select if all(a[5]==v['gold'] for a in v['past'])]
        r[label]=dict(questions=sum(len(v['past'])for v in select),old=caps15(select),allCorrect=caps15(good),
            ties=sum(sum(a[6] for a in v['past'])for v in select),
            correct=sum(sum(a[5]==v['gold'] for a in v['past'])for v in select))
    return r
def ratios15():
    tab=csv14(RES);checks=0
    for scope,data in book(RES)['scopes'].items():
        a=[v for v in tab if v['case'].split('_')[0]==scope];total=sum(float(v['den']) for v in a)
        for tag in ['early','late','final']:
            for attr in ['form','name','both']:
                eq(1-sum(float(v[tag+'_'+attr])for v in a)/total,data[tag+'_'+attr]['R'][0]);checks+=1
    for attr in ['form','name','both']:
        sub=[r for r in csv14(T15) if r['case'].startswith(attr+'_')]
        eq(1-sum(float(r['error'])for r in sub)/sum(float(r['energy'])for r in sub),book(T15)['scopes']['all']['transfer'][attr]['prefinal']['R'][0]);checks+=1
    return checks
def extension15(q):
    items,qs,base,full,y=panels15(q);r=read(OD/'questions.json')
    more=retrieve15(r);a=raw15(base,q).reshape(-1,4);extra=raw15(more,q).reshape(-1,6)
    labels=csv14(V15);joins=[];out=book(V15)
    for i,row in enumerate(labels):
        j=r[6*i]['i'];names=a[j].tolist()+extra[i].tolist()
        need(' '.join(names)==row['answers'] and row['reference']==inv.HUES[y[j]] and row['case']==items[j]['code'],'mapping')
        joins.append([v==row['reference'] for v in names])
    v=np.array(joins);stats=out['stats'];eq(v.sum(0),np.array(stats['counts']).ravel())
    need(v.all(1).sum()==stats['extended']['n'] and v[:,:4].all(1).sum()==stats['prior']['n'],'counts')
    return dict(joined=len(joins),eligible=int(v.all(1).sum()),total=int(v.sum()))
def main():
    q=prepare15();start=parent.now()
    stages={}
    for r in [A15,G15,T15,F15,PERM,NAMED,RES,INF,ORDER15,V15]:
        stages[r.name]=stageindex15(r)
        p=read(r/'offline_plan.json')
        need(all(stages[k]==h for k,h in p['inputs'].items()) and p['parent']==PARENT15,'dependency')
        helpers=p['spec'].get('helpers',p['spec'].get('helper',{}))
        if isinstance(helpers,str):helpers={'p4515_comparators.py':helpers}
        for k,h in helpers.items():need(file_sha(HERE/k)==h,'helper')
        if r==V15:need(file_sha(HERE/'p4515_order.py')==p['spec']['code'],'layout script')
    log={}
    for tag in ['facts_failed','transfer_failed','order_failed','order_quote_failed']:
        root=R15/tag
        need(not (root/'local/conclusion.json').exists() and not(root/'local/scores.npy').exists(),'failure')
        need(read(root/'offline_plan.json')['code']['p4515_'+tag.split('_')[0]+'.py']==file_sha(root/'source.txt'),'failed script')
        log[tag]=file_sha(root/'offline_plan.json')
    d=R15/'order_failed/local';ix=read(d/'index.json')
    need(ix['state']=='failed' and ix['files']==src.inventory(d) and ix['plan']==log['order_failed'],'pilot')
    failed=read(d/'pilot.json');replaced=read(OD/'pilot.json')
    need(not {r['family'] for r in failed}&{r['family'] for r in replaced},'pilot separation')
    extra=R15/'order_quote_failed/local'
    ix2=read(extra/'index.json')
    need(ix2['state']=='failed' and ix2['files']==src.inventory(extra) and ix2['plan']==log['order_quote_failed'],'pilot second')
    need(not {v['family']for v in read(extra/'pilot.json')}&{v['family'] for v in failed+replaced},'different families')
    need(read(DG/'index.json')['end']<ix['start'] and ix['end']<ix2['start'] and ix2['end']<read(OD/'index.json')['start'],'serial')
    result=dict(phase=4515,scope=MODE15,receipt=None,prior=PARENT15,stages=stages,
        code={p.name:file_sha(p)for p in sorted(HERE.glob('p4515_*.py'))},failed=log,coverage=coverage15(q),
        historic=history15(),ratios=ratios15(),challenge=extension15(q),
        limits='One node. Newly combined source counts, family-stratified, selected by existing provenance. No independent species blind claim. Template changes only. No weight write, no parameter-level inference or million extrapolation.')
    path=R15/'audit.json'
    if not path.exists():save(path,result)
    need(result==read(path),'audit')
    print(start,parent.now(),file_sha(path),result['coverage'],result['challenge'])
if __name__=='__main__':main()
