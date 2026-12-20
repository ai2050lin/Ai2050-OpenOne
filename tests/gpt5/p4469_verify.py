"""Integrity and cross-stage checks for P4469. Never accesses network or instantiates a model."""
import json,csv
import p4469_pairs as p, p4469_path as g, p4469_audit as a, p4469_continuation as c
import p4469_strength as y, p4469_fixed as f
from p4469_pairs import BASE,read,save,file_sha,b,check_write,need,digest,src,np,HERE,parent
def verify():
    check_write(BASE,2**20)
    stages={}
    for mod in [p,g,a,c,y,f]:
        d=mod.ROOT;key=d.name
        idx=read(d/'local/index.json')
        record=read(d/'preflight.json')
        print(parent.now(),key,idx['state'],flush=True)
        need(record['plan_sha256']==digest(read(d/'plan.json'))==digest(mod.design()[0]),'plan '+key)
        need(idx['files']==src.inventory(d/'local'),'files '+key)
        need(idx.get('run_id') is None,'local only')
        if mod==c:
            need(idx['state']=='failed' and 'shifted natural endpoint' in idx['error'],'failure retained')
        else:need(idx['state']=='completed',key)
        stages[key]=dict(state=idx['state'],plan=digest(mod.design()[0]),check=record['preflight_id'],
              matches=len(record['matches']),historical=len(record['historical_matches']),
              receipt=file_sha(d/'preflight.json'),index=file_sha(d/'local/index.json'),
              bytes=sum(x.stat().st_size for x in d.rglob('*') if x.is_file()))
    def tab(mod):return [json.loads(x) for x in (mod.D/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    A=tab(a);G=tab(g);F=tab(f);Y=tab(y)
    questions=read(g.D/'questions.json')['cases']
    s=read(f.D/'selection.json')
    for i,(x,h,k,z) in enumerate(zip(A,G,Y,questions,strict=True)):
        need(x['case_id']==h['case_id']==k['case_id']==z['case_id'],'row')
        need(x['first']==h['arms'],'first')
        need(p.aligned(z,questions[i^1]),'token identity')
        for arm,ref in [(nm,nm) for nm in y.BG]+[('transfer_all','inject'),('reset_all','clamp')]:
            need(k['first'][y.ARMS.index(arm)]==x['first'][g.NAMES.index(ref)],'first replay')
    need(len(F)==len(s['indices'])*len(s['arms']),'generations')
    for v in range(len(F)):
        i=s['indices'][v//len(s['arms'])]
        j=g.NAMES.index(s['arms'][v%len(s['arms'])])
        x=F[v]
        need(x['case_id']==G[i]['case_id'] and x['first']==G[i]['arms'][j] and x['arm']==g.NAMES[j],'fixed')
    cnt=read(f.D/'conclusion.json')
    with (f.D/'pairs.csv').open(encoding='utf-8-sig') as inp:
        for row in csv.DictReader(inp):
            cases=[x for x in F if x['panel']==row['panel'] and x['arm']==row['arm']]
            need(len(cases)==int(row['n']),'cases')
            equal=[x['closed'] and x['word']==x['first']==x['target'] for x in cases]
            need(sum(equal)==int(row['joint']) and sum(u and v for u,v in zip(equal[::2],equal[1::2]))==int(row['bilateral']),'joint')
    result=dict(stages=stages,code=file_sha(HERE/'p4469_verify.py'),natural=cnt['natural'],
        changed_tokens=cnt['changed_tokens'],rows=len(G),fixed_rows=len(F),scope='Local technical verification only')
    dest=BASE/'verification.json'
    if not dest.exists():save(dest,result)
    need(read(dest)==result,'verification drift')
    print(parent.now(),file_sha(dest),sum(m['bytes'] for m in stages.values()),cnt['natural'],flush=True)
if __name__=='__main__':verify()
