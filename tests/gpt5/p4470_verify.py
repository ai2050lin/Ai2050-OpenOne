"""P4470 local integrity checks. No network or model use. Requires all six successful local runs."""
import csv,json
import p4470_heads as h,p4470_rank as r,p4470_material as bad,p4470_material2 as p,p4470_natural as n,p4470_focus as f,p4470_transfer as v
from p4470_heads import BASE,read,save,src,need,digest,file_sha,np,check_write,parent,g,b
def csvtable(mod):
    with (mod.D/'pairs.csv').open(encoding='utf-8-sig') as records:return list(csv.DictReader(records))
def cases(mod):
    return [json.loads(s) for s in (mod.D/'case_results.jsonl').read_text(encoding='utf-8').splitlines()]
def verify():
    check_write(BASE,2**20)
    stages={}
    for mod in [h,r,bad,p,n,f,v]:
        d=mod.ROOT;key=d.name;idx=read(mod.D/'index.json')
        print(parent.now(),key,idx['state'],flush=True)
        pf=read(d/'preflight.json')
        need(digest(read(d/'plan.json'))==pf['plan_sha256']==digest(mod.design()[0]),'protocol '+key)
        need(idx['files']==src.inventory(mod.D),'hash '+key)
        need(idx.get('run_id') is None,'local')
        if mod==bad:need(idx['state']=='failed' and "KeyError: 'prior'" in idx['error'],'prior failure')
        else:need(idx['state']=='completed',key)
        stages[key]=dict(state=idx['state'],plan=pf['plan_sha256'],preflight=pf['preflight_id'],matches=len(pf['matches']),
           historical=len(pf['historical_matches']),receipt=file_sha(d/'preflight.json'),index=file_sha(mod.D/'index.json'),
           bytes=sum(x.stat().st_size for x in d.rglob('*') if x.is_file()))
    split=read(h.D/'selection.json');q=read(g.D/'questions.json')['cases']
    land={k:{x['family'] for j,x in enumerate(q) if split['folds'][j//8]==k} for k in ('train','test')}
    need(land['train'].isdisjoint(land['test']),'old fold overlap')
    query=read(n.D/'questions.json')['cases'];known={x['family'] for x in g.p.data()['cases']}
    targets=[x for x in query if x['panel']=='new']
    need(not {x['family'] for x in targets}&known,'source family overlap')
    need(len({x['symbol'] for x in targets})==len({x['pair'] for x in targets})*2,'subjects')
    natural=cases(n);natural_by_id={x['case_id']:x for x in natural}
    for i,x in enumerate(query):
        need(x['case_id']==natural[i]['case_id'],'row')
        donor=query[i^1];key='P' if x['panel']=='organ' else 'N'
        changed={u for u,(l,w) in enumerate(zip(x['ids'],donor['ids'],strict=True)) if l!=w}
        need(changed and changed.issubset(set(x['spans'][key])) and x['spans']==donor['spans'],'scope')
    for mod in [f,v]:
        names=read(mod.D/'selection.json')['arms']
        table=cases(mod)
        pred=np.array([x['first'] for x in table])
        measured=np.load(mod.D/'scores.npy')[:len(pred)]
        need(np.array_equal(pred,b.color(measured.reshape(-1,16),g.p.m.ident()).reshape(pred.shape)),'choice')
        if mod==f:
            need(len(table)==len(q),'old rows')
            for j,x in enumerate(table):
                need(x['case_id']==q[j]['case_id'] and x['fold']==split['folds'][j//8],'fold')
        if mod==v:
            for j,x in enumerate(table):
                y=natural_by_id[x['case_id']]
                need(y['strict'] and y['stage']=='main' and y['word']==x['original'] and x['target']==table[j^1]['original'],'natural')
            for rec in csvtable(mod):
                if rec['group']!='all':continue
                sel=[x for x in table if x['panel']==rec['panel']]
                j=names.index(rec['arm'])
                got=[x['first'][j]==x['target'] for x in sel]
                need(int(rec['hit'])==sum(got) and int(rec['bilateral'])==sum(u and w for u,w in zip(got[::2],got[1::2])),'transfer')
    obj=dict(stages=stages,code=file_sha(h.HERE/'p4470_verify.py'),local=True,
            natural=len(query),new_families=len({x['family'] for x in targets}),eligible=len(cases(v)))
    dest=BASE/'verification.json'
    if not dest.exists():save(dest,obj)
    need(read(dest)==obj,'receipt drift')
    print(parent.now(),file_sha(dest),sum(x['bytes'] for x in stages.values()),flush=True)
if __name__=='__main__':verify()
