"""Species-level flower colour coverage, source concordance and genus prediction."""
import csv
import gzip
import hashlib
import json
import math
import shutil
import sys
from collections import Counter,defaultdict
from pathlib import Path
from urllib.request import Request

import numpy as np
from flower_colour_material import ROOT,OUT,PARENT,METHOD
from real_object_color_material import COLORS
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save,runtime_identity
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

ENTRY=Path(__file__).resolve()
SRC=dict(GBIF='GBIF_FC_frequent',TRY='TRY_FC_frequent',BIEN='BIEN_FC_frequent',eFloras='eFloras_FC')
RULES=dict(source='Use the published species-level file DOI 10.5281/zenodo.19130722. Restrict attributes to the flower. Preserve all raw source strings. Any nonmissing value counts as available. Only an exact single English basic colour is directly usable (grey=gray). If every nonempty source is usable and agrees, use one vote per standardized binomial. Cross-database agreement requires at least two named databases. Distinct databases can share observations. Multi-colour, ties, textual uncertainty, discordance, missing, and low support are retained.',
    prediction='Split by standardized species name using BLAKE2s first eight hex digits modulo five (zero held). The first 120 input rows were inspected to implement parsing and are always development. Freeze inputs before scoring. Predict a held species with the global training counts plus one pseudocount per colour or training genus counts shrunk toward the global prior using eleven pseudo-observations; no test answer as input. Confirm on species supported by at least two agreeing databases, show one-source results separately, group uncertainty by genus. An unseen genus defaults to global. Does not test generalization of the within-genus effect to entirely unseen genera.',
    qwen='From the previous 44-species study match exact standardized scientific name, only flower questions, preserve two common-name and two Latin-name frames; fixed weights, no new forward. One complete lowercase basic-colour word before EOS. Score vs the consensus modal colour of this source and original locally acceptable set independently. Repeated prompt forms on one species are not independent.',
    gate='A genus contributes if both the lower 95% genus-cluster interval for top1 gain and the lower interval for log loss improvement exceed zero in the corroborated held panel with >=100 genera. The new source supplies external references only, never upgrades a causal claim.')

def read(p):return json.loads(p.read_bytes())
def dataset():
    with (OUT/'species.csv').open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def lines(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def name(r):return r['standard_taxon_name_binominal'].strip()
def held(n,i):return i>=120 and int(hashlib.blake2s(n.encode()).hexdigest()[:8],16)%5==0
def norm(v):
    v=v.strip().lower()
    return 'gray' if v=='grey' else v
def measure(w,qs):
    counts=Counter();bins=Counter();sources=Counter();terms=defaultdict(Counter);pairs=defaultdict(Counter);colour_counts=defaultdict(Counter)
    total=np.zeros(len(COLORS));train=defaultdict(lambda:np.zeros(len(COLORS))); data={};train_gen=set();held_gen=set()
    with gzip.open(w/'flower-references.jsonl.gz','wt',encoding='utf8') as f:
        for r,q in zip(dataset(),qs,strict=True):
            n=name(r);assert n==q['case_id'];g=q['family_id'];v={s:r[col].strip() for s,col in SRC.items() if r[col].strip().lower() not in ('','na','nan','null')}
            basic={s:norm(h) for s,h in v.items() if norm(h) in COLORS};counts['with_any']+=bool(v);counts['any_exact']+=bool(basic)
            for k,h in v.items():sources[k]+=1;terms[k][h]+=1
            for i,k in enumerate(SRC):
                for l in list(SRC)[i+1:]:
                    if k in basic and l in basic:
                        t=pairs[k+' / '+l];t['both_single']+=1;t['agree']+=basic[k]==basic[l]
            values=set(basic.values());label=None
            if not v:status='no colour'
            elif len(v)!=len(basic):status='unparsed or complex'
            elif len(values)>1:status='different source colours'
            else:label=next(iter(values));status='one source' if len(basic)==1 else 'corroborated'
            bins[status]+=1
            if label:
                data[n]=(label,status,g,q['split']);ix=COLORS.index(label);colour_counts[status][label]+=1
                if q['split']=='train':total[ix]+=1;train[g][ix]+=1;train_gen.add(g)
                else:held_gen.add(g)
            f.write(json.dumps([n,g,q['split'],v,status,label],ensure_ascii=False,separators=(',',':'))+'\n')
    prior=(total+1)/(total.sum()+len(COLORS));results=defaultdict(lambda:defaultdict(lambda:np.zeros(5)))
    with gzip.open(w/'held-by-species.jsonl.gz','wt',encoding='utf8') as f:
        for n,(c,status,g,split) in data.items():
            if split!='held':continue
            h=train[g];p=(h+11*prior)/(h.sum()+11);i=COLORS.index(c)
            v=np.array([1,prior.argmax()==i,p.argmax()==i,-math.log(prior[i]),-math.log(p[i])])
            results[status][g]+=v;f.write(json.dumps([n,g,c,status,COLORS[int(prior.argmax())],COLORS[int(p.argmax())],float(prior[i]),float(p[i])])+'\n')
    def score(groups):
        a=np.stack(list(groups.values()));v=a.sum(axis=0);N=v[0]
        def ci(i,j):
            d=a[:,i]-a[:,j];m=d.sum()/N;se=(len(a)/(len(a)-1)*sum((d-m*a[:,0])**2))**.5/N
            return [m-1.96*se,m+1.96*se]
        return dict(n=int(N),genera=len(groups),global_top=v[1]/N,genus_top=v[2]/N,global_loss=v[3]/N,genus_loss=v[4]/N,gain95=ci(2,1),loss_improvement95=ci(3,4))
    panel={k:score(rows) for k,rows in results.items()};cross=panel.get('corroborated',{})
    matched=defaultdict(Counter);distinct=defaultdict(set);hist=[];known={}
    for rr in lines(PARENT/'case_results.jsonl'):
        if rr['task']!='colour' or rr['part']!='flower':continue
        n=rr['noun'];cell=rr['mode']+'/'+str(rr['frame']);v=data.get(n)
        z=matched[cell];z['original_questions']+=1
        if not v:continue
        ref,grade,_,_=v;prediction=norm(rr['output']) if rr['eos'] and rr['format_ok'] else None
        z['comparable']+=1;z['new_hit']+=prediction==ref;z['old_hit']+=bool(rr['correct']);z['reference_overlap']+=ref in rr['answers']
        z['corroborated']+=grade=='corroborated';distinct[grade].add(n);known[n]=rr['answers']
        hist.append(dict(case_id=rr['case_id'],name=n,reference=ref,reference_grade=grade,original_reference=rr['answers'],observed=rr['output'],eos=rr['eos']))
    with (w/'case_results.jsonl').open('w',encoding='utf-8') as f:
        for r in hist:f.write(json.dumps(r)+'\n')
    return dict(rows=len(qs),unique_names=len({q['case_id'] for q in qs}),with_any=counts['with_any'],any_exact=counts['any_exact'],status=bins,source_counts=sources,
        source_pairs=pairs,colour_counts=colour_counts,panels=panel,novel_held_genera=len(held_gen-train_gen),known_model_names={k:len(v) for k,v in distinct.items()},model=matched,
        passed=bool(cross and cross['genera']>=100 and cross['gain95'][0]>0 and cross['loss_improvement95'][0]>0),
        source_strings={k:dict(v.most_common(35)) for k,v in terms.items()})

def run(token):
    client=Client(token_file=token);s=read(OUT/'source.json');h=read(OUT/'history.json')
    assert all(file_sha(OUT/v['local'])==v['sha256'] for v in s['files'])
    assert client.request('/runs/'+h['parent']+'/receipt?verify=true')['receipt_sha256']==h['receipt']
    w=checked_dir(OUT/'analysis',230*2**20,operation='独立物种花色的跨资料验证')
    qs=[dict(case_id=name(r),family_id=name(r).split()[0],split='held' if held(name(r),i) else 'train') for i,r in enumerate(dataset())]
    assert len(qs)==len({q['case_id'] for q in qs})
    qfile=w/'questions.jsonl.gz'
    with qfile.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as f:
        for q in qs:f.write((json.dumps(q,separators=(',',':'))+'\n').encode())
    par=read(PARENT/'protocol.json');code=file_sha(ENTRY)
    plan=par|dict(title='十万级真实物种的花色参照、跨数据库分歧和同属预测',objective='有花色记录、来源一致和经过模型验证的独立物种各有多少？同属信息能否预测未见物种的花色？',
        hypothesis='同属信息在不同来源一致的材料上改善留出预测，资料覆盖明显大于模型证据覆盖。',principle=RULES['prediction'],criteria=RULES['gate'],alternatives='标签只有集中先验或来源偏差；同属关联对独立物种没有额外预测力。',
        dataset=dict(id='global-flower-species-source-map',revision=s['doi'],case_count=len(qs),content_sha256=file_sha(OUT/'species.csv'),split_manifest_sha256=file_sha(qfile),exposure='Public reference and pre-existing model responses. First 120 rows permanently on development side.'),
        acquisition=par['acquisition']|dict(inputs_sha256=digest([file_sha(OUT/'species.csv'),file_sha(PARENT/'case_results.jsonl')]),code_sha256=code,environment_sha256=digest(runtime_identity()),generation=dict(new_forward=False,source_run=h['parent']),capture=dict(layers=['archived model output'],readouts=['complete flower answers'],boundary='Read previous Qwen result plus public flower references, no new neural activation.',targets=[])),
        analysis=dict(method_version=METHOD,selection=RULES,code_sha256=code,scoring_sha256=digest(RULES),required_artifact_roles=['questions','case_results','results']),entrypoint_sha256=code)
    validate_plan(plan);rid='flower-global-'+digest(plan)[:22];pf=client.preflight(plan);save(w/'preflight.json',pf)
    save(w/'registration.json',client.start(pf,rid,'new_acquisition','首次用独立的全球物种级来源建立花色库，分列单一来源、跨库一致和分歧，并复用原花色题核查模型。',h['parent']))
    save(w/'protocol.json',plan);shutil.copyfile(ENTRY,w/'test.py')
    for n in ('source.json','history.json','README.txt'):shutil.copyfile(OUT/n,w/n)
    shutil.copyfile(ENTRY.with_name('flower_colour_material.py'),w/'source-retrieval.py')
    report=dict(run=rid,state='completed',source=s['doi'],parent=h['parent'])
    try:report.update(measure(w,qs))
    except Exception as e:report.update(state='failed',error=repr(e))
    report=json.loads(json.dumps(report,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)));save(w/'conclusion.json',report)
    roles={'questions.jsonl.gz':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','test.py':'script','conclusion.json':'results','source.json':'reproducibility','history.json':'reproducibility','README.txt':'evidence','flower-references.jsonl.gz':'evidence','held-by-species.jsonl.gz':'evidence','source-retrieval.py':'script'}
    save(w/'files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (w/k).is_file()]))
    ack=client.submit(rid,w/'files.json',report['state'],json.dumps({k:v for k,v in report.items() if k!='source_strings'},ensure_ascii=False))
    ver=client.request('/runs/'+rid+'/receipt?verify=true');assert ver['readback_verified'] and ver['receipt_sha256']==ack['receipt_sha256']
    for a in ver['artifacts']:
        with client.http.open(Request(client.base+'/api/test-archive/objects/'+a['sha256'],headers=client.auth),timeout=160) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a['sha256']==file_sha(w/a['name'])
    save(OUT/'closeout.json',dict(run=rid,receipt=ver['receipt_sha256'],evidence=ver['evidence_status'],artifacts=len(ver['artifacts'])))
    print(json.dumps({k:v for k,v in report.items() if k!='source_strings'}),flush=True)
    if 'error' in report:raise RuntimeError(report['error'])

if __name__=='__main__':run(sys.argv[1])
