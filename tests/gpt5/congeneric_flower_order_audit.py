"""Preregistered CPU reuse of a crossed true/missing-key experiment."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlencode
from urllib.request import Request
import numpy as np
from congeneric_flower_material import OUT,ROOT
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

METHOD='congeneric-lookup-ordinal-pair-audit.v1'
ENTRY=Path(__file__).resolve();DEST=OUT/'order-audit'
RULES=dict(interaction='Freeze before inspecting answers. On the same target/rows/colour words, compare complete answers when the order of plants matches the order of their true colour entries vs when it is reversed. Bias is aligned-minus-reversed target accuracy, averaged within genus; test whether masked bias minus linked bias exceeds 0.15 and the two-sided 99% genus bootstrap lower bound exceeds zero with >=12 held genera in the direct Latin route. Alias route report all, 8/8 recognized and other genera separately. When no held data, record unavailable. Genus-bootstrap at fixed seed 129939, 20000 replicates.',
    pairs='For each displayed card compare both queried species, with all four orders in both linked and masked. Count both right, both precisely swapped, same listed colour, both same unlisted response, and other. Count families with both answers correct in ALL FOUR layouts. Check which initial position contains the true colour and true plant separately. Also compare exact 8/8 recognition with a normalized name-character-trigram Jaccard option predictor. Ties pick the first printed letter. Pronunciation, ambiguous vernacular names and semantic knowledge outside lexical matching remain uncontrolled.')
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def prepare(work,token):
    checked_dir(DEST,32*2**20,operation='缺键序位解释预冻结');c=Client(token_file=token)
    queries=[]
    for k,v in [('method',METHOD),('q','顺序对齐'),('q','档案赋色'),('method','congeneric-flower-alias-reference-key.v1')]:
        res=c.request('/runs?'+urlencode({k:v,'limit':40}));queries.append(dict(query={k:v},total=res['total'],ids=[r['id'] for r in res['items']]))
    assert queries[0]['total']==0
    p=read(OUT/'plan.json');src=read(work/'conclusion.json')['run']
    plan=p|dict(title='移除真实花色索引后是否把两张清单按行配对：同属逐题顺序审计',objective='花色键缺失时，是否按植物行与色表相同序号作答？真键恢复后这种顺序效应是否变化？',
        hypothesis='缺键时顺序对齐影响正确率，给出真键后偏差减小。',alternatives='不受对齐影响、固定猜同色、模型不在两个表项中选择或无法识别目标。',principle=RULES['pairs'],criteria=RULES['interaction'],
        entrypoint_sha256=file_sha(ENTRY),analysis=dict(method_version=METHOD,selection=RULES,code_sha256=file_sha(ENTRY),scoring_sha256=digest(RULES),required_artifact_roles=['questions','case_results','results']))
    validate_plan(plan);pf=c.preflight(plan)
    save(DEST/'early-preflight.json',pf);save(DEST/'history.json',dict(queries=queries,parent=src));save(DEST/'protocol.json',plan)
    print(src,digest(plan),flush=True)

def cis(a):
    if not a:return {}
    b=np.asarray(a);boot=np.random.default_rng(129939).choice(b,(20000,len(b))).mean(1)
    return dict(mean=float(b.mean()),ci99=np.quantile(boot,[.005,.995]).tolist())
def grams(s):
    x=' '+' '.join(re.findall('[a-z]+',s.casefold()))+' ';return {x[i:i+3] for i in range(len(x)-2)}
def measure(w):
    qs={q['case_id']:q for q in rows(w/'questions.jsonl')};data=rows(w/'case_results.jsonl');ident=defaultdict(list);gr=defaultdict(list);eligible=set()
    for r in data:
        if r.get('missing'):continue
        q=qs[r['case_id']];g=q['family_id'];stage=q['stage']
        if q['task']=='identity':
            m=re.search(r'Match the plant named (.*?) to its other name.*?\na\) (.*?)\nb\) (.*?)\n',q['prompt'],re.S);assert m
            one=grams(m[1]);js=lambda target:len(one&grams(target))/max(1,len(one|grams(target)))
            a,b=js(m[2]),js(m[3]);pred='a' if a>=b else 'b';ident[stage,g].append((bool(r['correct']),pred==q['expected']))
        if q['task']=='lookup':gr[stage,q['mode'],g].append((q,r))
    identity={}
    for st in ('discovery','held'):
        pool=[(g,z) for (s,g),z in ident.items() if s==st];assert all(len(z)==8 for _,z in pool)
        eligible.update((st,g) for g,z in pool if all(x for x,_ in z))
        identity[st]=dict(genera=len(pool),both_names_all8=sum(all(x for x,_ in z) for _,z in pool),lexical_all8=sum(all(y for _,y in z) for _,z in pool))
    cases=[];sets=defaultdict(list)
    for (st,mode,g),records in gr.items():
        assert len(records)==16;d=defaultdict(Counter);states={}
        for q,r in records:
            m=re.search(r'Specimen index\n1: (.*?)\n2: (.*?)\nFlower color index\nA: (.*?)\nB: (.*?)\n',q['prompt'])
            assert m and set([m[1],m[2]])=={q['noun'],q['other']} and set([m[3],m[4]])=={q['color'],q['other_color']}
            first_plant=m[1]==q['noun'];first_color=m[3]==q['color'];aligned=first_plant==first_color;linked=q['card'];hits=int(r['correct'])
            row=d[linked]
            for label,test in [('aligned',aligned),('reversed',not aligned),('first_plant',first_plant),('second_plant',not first_plant),('first_color',first_color),('second_color',not first_color)]:
                if test:row[label]+=hits;row[label+'_n']+=1
            states.setdefault((linked,q['frame']),[]).append((r['output'],r['eos'],q['color'],q['other_color']))
        cats=defaultdict(Counter)
        for (arm,f),v in states.items():
            assert len(v)==2
            if all(end and x==y for x,end,y,_ in v):tag='both correct'
            elif all(end and x==other for x,end,_,other in v):tag='both swapped'
            elif v[0][0]==v[1][0] and all(t[1] for t in v):tag='same listed' if v[0][0] in (v[0][2],v[0][3]) else 'same unlisted'
            else:tag='mixed or incomplete'
            cats[arm][tag]+=1
        for row in d.values():assert all(row[k+'_n']==4 for k in ('aligned','reversed','first_plant','second_plant','first_color','second_color'))
        rec=dict(case_id=f'{st}-{g}-{mode}',stage=st,genus=g,mode=mode,recognized=(st,g) in eligible,counts=d,pairs=cats,
            difference=((d['masked']['aligned']-d['masked']['reversed'])-(d['linked']['aligned']-d['linked']['reversed']))/4)
        cases.append(rec)
        for view in ('all','recognized' if rec['recognized'] else 'other'):sets[st,mode,view].append(rec)
    summary={}
    for (st,mode,which),rec in sets.items():
        arms={}
        for arm in ('linked','masked'):
            cc=Counter();pair=Counter()
            for r in rec:cc.update(r['counts'][arm]);pair.update(r['pairs'][arm])
            arms[arm]=dict(counts=cc,pair_categories=pair,invariant_both=sum(r['pairs'][arm]['both correct']==4 for r in rec))
        summary['/'.join((st,mode,which))]=dict(n=len(rec),arms=arms,alignment_change=cis([r['difference'] for r in rec]))
    primary=summary.get('held/latin/all');passed=bool(primary and primary['n']>=12 and primary['alignment_change']['mean']>.15 and primary['alignment_change']['ci99'][0]>0)
    with (DEST/'case_results.jsonl').open('w',encoding='utf8') as f:
        for r in cases:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    return dict(identity=identity,panels=summary,primary_passed=passed,primary_available=primary is not None)

def run(work,token):
    c=Client(token_file=token);plan=read(DEST/'protocol.json');h=read(DEST/'history.json');rid='flower-key-order-'+digest(plan)[:22]
    assert plan['analysis']['code_sha256']==file_sha(ENTRY) and read(DEST/'early-preflight.json')['plan_sha256']==digest(plan)
    parent=h['parent'];ack=c.request('/runs/'+parent+'/receipt?verify=true');assert ack['readback_verified']
    for n in ('case_results.jsonl','questions.jsonl','protocol.json','conclusion.json'):assert next(a['sha256'] for a in ack['artifacts'] if a['name']==n)==file_sha(work/n)
    pf=c.preflight(plan);save(DEST/'final-preflight.json',pf)
    assert any(v['run_id']==parent and v['suggestion']=='reuse_acquisition' for v in pf['matches'])
    save(DEST/'registration.json',c.start(pf,rid,'analysis_only','复用同一批原题和输出，以正反顺序平衡的逐属比较区分按行配对、固定抄首色及跟随提问目标。',parent))
    shutil.copyfile(work/'questions.jsonl',DEST/'questions.jsonl');shutil.copyfile(ENTRY,DEST/'test.py')
    rep=dict(run=rid,parent=parent,state='completed')
    try:rep.update(measure(work))
    except Exception as exc:rep.update(state='failed',error=repr(exc))
    save(DEST/'conclusion.json',rep)
    roles={'protocol.json':'protocol','case_results.jsonl':'case_results','questions.jsonl':'questions','conclusion.json':'results','early-preflight.json':'reproducibility','history.json':'reproducibility','test.py':'script'}
    save(DEST/'manifest.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in roles.items() if (DEST/n).is_file()]))
    ack=c.submit(rid,DEST/'manifest.json',rep['state'],json.dumps({k:v for k,v in rep.items() if k!='panels'}))
    ver=c.request('/runs/'+rid+'/receipt?verify=true');assert ack['receipt_sha256']==ver['receipt_sha256'] and ver['readback_verified']
    for a in ver['artifacts']:
        with c.http.open(Request(c.base+'/api/test-archive/objects/'+a['sha256'],headers=c.auth),timeout=120) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a['sha256']==file_sha(DEST/a['name'])
    save(DEST/'closeout.json',dict(run=rid,receipt=ver['receipt_sha256'],artifacts=len(ver['artifacts']),evidence=ver['evidence_status']))
    if 'error' in rep:raise RuntimeError(rep['error'])
    print(rid,rep['primary_passed'])
if __name__=='__main__':{'prepare':prepare,'run':run}[sys.argv[1]](Path(sys.argv[2]),sys.argv[3])
