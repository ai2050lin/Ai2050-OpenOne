"""Predict catalogue colour from product type; separate physical variants from concepts."""
import gzip
import hashlib
import json
import math
import shutil
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request

import numpy as np
from abo_colour_material import METHOD,OUT,PARENT,ROOT
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save,runtime_identity
from real_object_color_material import COLORS
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

ENTRY=Path(__file__).resolve()
RULES=dict(unit='Union repeated item IDs across marketplaces. One vote per distinct listing ID with exactly one product type, image identity, and one exact basic colour. Standardized en_US colours take precedence per entry over verbatim tags. Exclude mixed, unknown and unmapped terms; preserve exclusion and all listed colours. No product title, brand, colour code or material may be used for prediction.',
    split='Group all primary image IDs linked by the same item ID, including excluded items. Sort and take minimum ID as connected-component key. BLAKE2s first eight hex of key modulo five, zero is test. Products without images are retained in the inventory only. Secondary pictures, design relatives and sales/population representativeness are uncontrolled.',
    method='Predict most likely of the eleven colours using global training counts and one uniform pseudo-observation per colour, or within-type counts plus eleven global pseudo-observations. On exact unambiguous name matches to prior model prompts, compare both predictors and mean of two within-11-colour model softmax distributions. Include a complete-inventory category-only hindsight bound sum_t max_c n_tc/N. Report held accuracy and nats log loss, paired 95% intervals clustered on photo component. Monosemous lexical mapping is not guaranteed.',
    gate='Type contributes if on all eligible held items accuracy increases AND log loss decreases vs global, with both paired 95% intervals excluding zero. No intervention or new neural data in this analysis.')

def read(path):return json.loads(path.read_bytes())
def rows(path):return [json.loads(line) for line in path.read_bytes().splitlines()]
def scan():
    with tarfile.open(OUT/'abo-listings.tar','r:') as tar:
        members=sorted((m for m in tar if m.isfile() and m.name.startswith('listings/metadata/') and m.name.endswith('.json.gz')),key=lambda m:m.name)
        assert len(members)>1
        for m in members:
            with gzip.GzipFile(fileobj=tar.extractfile(m)) as f:
                for line in f:yield json.loads(line)

def identity():
    items=defaultdict(set); parent={}
    def root(a):
        while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
        return a
    for r in scan():
        ids=items[r['item_id']];image=r.get('main_image_id')
        if image:
            parent.setdefault(image,image)
            if ids:
                a,b=sorted((root(next(iter(ids))),root(image)))
                parent[b]=a
            ids.add(image)
    return {k:root(next(iter(s))) if s else None for k,s in sorted(items.items())}

def measure(work,questions):
    tags=defaultdict(set);types=defaultdict(set);domains=Counter();n=0
    for r in scan():
        key=r['item_id'];domains[r.get('domain_name','')]+=1;n+=1
        for t in r.get('product_type',[]):types[key].add(t['value'].strip())
        for col in r.get('color',[]):
            if col.get('language_tag')!='en_US':continue
            for val in col.get('standardized_values') or [col.get('value','')]:
                term=val.strip().lower()
                if term:tags[key].add('gray' if term=='grey' else term)
    colour_ix={c:i for i,c in enumerate(COLORS)};reasons=Counter();examples={};allc=Counter()
    type_counts=defaultdict(lambda:np.zeros(len(COLORS),dtype=int));training=defaultdict(lambda:np.zeros(len(COLORS),dtype=int));tot=np.zeros(len(COLORS))
    parts=Counter();catalog_types=set();eligible=[]
    with gzip.open(work/'catalog-evidence.jsonl.gz','wt',encoding='utf-8') as out:
        for q in questions:
            k=q['case_id'];t=types[k];cs=tags[k];catalog_types.update(t);allc.update(cs)
            why='eligible'
            if len(t)!=1:why='missing or conflicting type'
            elif not cs:why='missing en_US colour'
            elif len(cs)>1:why='multiple or conflicting colour names'
            elif next(iter(cs)) not in colour_ix:why='non-basic listed colour'
            elif not q['family_id']:why='missing primary image'
            reasons[why]+=1
            if why=='eligible':
                category=next(iter(t));c=colour_ix[next(iter(cs))];eligible.append((q,category,c));type_counts[category][c]+=1;parts[q['split']]+=1
                if q['split']=='train':training[category][c]+=1;tot[c]+=1
                if category not in examples:examples[category]={}
                examples[category].setdefault(COLORS[c],k)
            out.write(json.dumps([k,sorted(t),sorted(cs),q['family_id'],q['split'],why],separators=(',',':'))+'\n')
    prior=(tot+1)/(tot.sum()+len(COLORS));assert tot.sum()>0
    model=defaultdict(lambda:defaultdict(list))
    for r in rows(PARENT/'case_results.jsonl'):
        if r.get('source')!='VG' or len(r.get('scores',[]))!=len(COLORS):continue
        a=np.asarray(r['scores'],dtype=float);p=np.exp(a-a.max());model[r['noun'].casefold()][r['family_id']].append(p/p.sum())
    pred={k:np.mean(arr,axis=0) for k,v in model.items() if len(v)==1 for arr in v.values() if len(arr)==2}
    per=defaultdict(Counter);clusters=[defaultdict(lambda:np.zeros(7)) for _ in range(2)]
    with gzip.open(work/'held-predictions.jsonl.gz','wt',encoding='utf-8') as f:
        for q,t,c in eligible:
            if q['split']!='held':continue
            h=training[t];p=(h+11*prior)/(h.sum()+11);name=t.replace('_',' ').casefold();pp=[prior,p]
            if name in pred:pp.append(pred[name])
            vec=[1]
            for i,v in enumerate(pp):
                hit=float(v.argmax()==c);loss=-math.log(max(v[c],1e-15));vec.extend([hit,loss]);per[t]['hit'+str(i)]+=int(hit)
            per[t]['n']+=1
            clusters[0][q['family_id']][:5]+=vec[:5]
            if len(pp)==3:clusters[1][q['family_id']]+=vec
            f.write(json.dumps([q['case_id'],t,COLORS[c],[COLORS[int(v.argmax())] for v in pp],[float(v[c]) for v in pp]])+'\n')
    def summary(group,has_model):
        if not group:return dict(n=0)
        a=np.stack(list(group.values()));v=a.sum(axis=0);res=dict(n=int(v[0]),image_groups=len(group))
        for j,label in enumerate(['global','type','model'] if has_model else ['global','type']):
            res[label]=dict(accuracy=v[1+j*2]/v[0],loss=v[2+j*2]/v[0])
        for j,k,name in [(3,1,'accuracy_gain'),(2,4,'loss_improvement')]:
            d=a[:,j]-a[:,k];e=d.sum()/v[0];se=np.sqrt((np.square(d-e*a[:,0]).sum()*len(a)/(len(a)-1)))/v[0]
            res[name]=[e-1.96*se,e+1.96*se]
        return res
    allheld=summary(clusters[0],False);matched=summary(clusters[1],True)
    matched_types=[t for t in per if t.casefold().replace('_',' ') in pred]
    with (work/'case_results.jsonl').open('w',encoding='utf-8') as f:
        for t,x in sorted(type_counts.items()):
            f.write(json.dumps(dict(case_id=t,counts=dict(zip(COLORS,map(int,x))),examples=examples[t],test=per[t],matched=t in matched_types))+'\n')
    return dict(rows=n,ids=len(questions),type_count=len(catalog_types),types_eligible=len(type_counts),eligible=len(eligible),
        listed_colour_ids=len({q['case_id'] for q in questions if tags[q['case_id']]}),domains=domains,reasons=reasons,parts=parts,
        hindsight_category_bound=sum(int(x.max()) for x in type_counts.values())/len(eligible),held=allheld,matched=matched,
        matched_types=sorted(matched_types),multi_basic_types=sum(int(np.count_nonzero(x)>1) for x in type_counts.values()),
        passed=bool(allheld['accuracy_gain'][0]>0 and allheld['loss_improvement'][0]>0))

def run(token):
    src=read(OUT/'source.json');assert file_sha(OUT/'abo-listings.tar')==src['sha256']
    parent=read(OUT/'history.json')['parent'];client=Client(token_file=token)
    assert client.request('/runs/'+parent+'/receipt?verify=true')['receipt_sha256']==read(OUT/'history.json')['receipt']
    print('Preparing image groups without inspecting answer labels',flush=True)
    groups=identity();questions=[dict(case_id=k,family_id=v,split='none' if not v else 'held' if int(hashlib.blake2s(v.encode()).hexdigest()[:8],16)%5==0 else 'train') for k,v in groups.items()]
    w=checked_dir(OUT/'analysis',256*2**20,operation='商品物类颜色冻结与留出验证')
    cf=w/'questions.jsonl.gz'
    with cf.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as f:
        for q in questions:f.write((json.dumps(q,separators=(',',':'))+'\n').encode())
    base=read(PARENT/'protocol.json');code=file_sha(ENTRY);sha=file_sha(cf)
    plan=base|dict(title='商品目录中只知物品类型能猜中多少颜色：ABO 整组留出与归档模型对照',objective='同类商品会有几种颜色，商品类别能预测个体款号的选色到什么程度？',
        principle=RULES['method'],hypothesis='同类商品存在可泛化的颜色倾向，同时类内真实变体约束类别猜色的上限。',alternatives='商品类和统一猜色相当，或数据只区分了标签惯例。',criteria=RULES['gate'],
        dataset=dict(id='amazon-berkeley-objects-catalog',revision=src['sha256'],exposure='Public catalogue. Group split frozen before outcome analysis. Qwen colour distributions reused from previously exposed VG object questions.',case_count=len(questions),content_sha256=src['sha256'],split_manifest_sha256=sha),
        acquisition=base['acquisition']|dict(inputs_sha256=digest([src['sha256'],file_sha(PARENT/'case_results.jsonl')]),code_sha256=code,environment_sha256=digest(runtime_identity()),
            generation=dict(new_forward=False,source_run=parent),capture=dict(layers=['archived output logits'],readouts=['last token of two prior real-object prompts'],boundary='CPU only. Listed item colour vs retained colour logits; no new neural measurements.',targets=[])),
        analysis=dict(method_version=METHOD,selection=RULES,code_sha256=code,scoring_sha256=digest(RULES),required_artifact_roles=['questions','results','case_results']),entrypoint_sha256=code)
    validate_plan(plan);rid='abo-color-'+digest(plan)[:22];pf=client.preflight(plan);save(w/'preflight.json',pf)
    reason='首次以同物类的真实商品变体测量仅知类别的上限，按主图整组留出，严格同名处复用已有 Qwen 答案。'
    ack=client.start(pf,rid,'new_acquisition',reason,parent);save(w/'registration.json',ack);save(w/'protocol.json',plan)
    shutil.copyfile(ENTRY,w/'test.py');shutil.copyfile(OUT/'source.json',w/'source.json');shutil.copyfile(OUT/'history.json',w/'history.json')
    report=dict(run=rid,state='completed',source=src,parent=parent)
    try:report.update(measure(w,questions))
    except Exception as e:report.update(state='failed',error=repr(e))
    save(w/'conclusion.json',report)
    roles={'questions.jsonl.gz':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','test.py':'script','conclusion.json':'results','source.json':'reproducibility','history.json':'reproducibility','held-predictions.jsonl.gz':'evidence','catalog-evidence.jsonl.gz':'evidence'}
    shutil.copyfile(ENTRY.with_name('abo_colour_material.py'),w/'source-retrieval.py');roles['source-retrieval.py']='script'
    save(w/'files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (w/k).is_file()]))
    ack=client.submit(rid,w/'files.json',report['state'],json.dumps(report,ensure_ascii=False))
    receipt=client.request('/runs/'+rid+'/receipt?verify=true');assert receipt['readback_verified'] and receipt['receipt_sha256']==ack['receipt_sha256']
    for a in receipt['artifacts']:
        with client.http.open(Request(client.base+'/api/test-archive/objects/'+a['sha256'],headers=client.auth),timeout=160) as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==a['sha256']==file_sha(w/a['name'])
    save(OUT/'closeout.json',dict(run=rid,receipt=ack['receipt_sha256'],evidence=receipt['evidence_status'],artifacts=len(receipt['artifacts'])))
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if report['state']=='failed':raise RuntimeError(report['error'])

if __name__=='__main__':run(sys.argv[1])
