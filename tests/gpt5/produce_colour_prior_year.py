"""Can an earlier, separate field trial predict the eventual colour of the same accession?"""
from collections import Counter,defaultdict
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from produce_state_sources import OUT
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save,runtime_identity
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
from real_object_color_material import write_lines,COLORS

DEST=OUT/'prior-trials';ENTRY=ROOT/'tests/gpt5/produce_colour_prior_year.py'
METHOD='same-cultivar-colour-prior-year.v1'
RULE=dict(unit='All phenotypic records with an explicitly decodable single early and late basic colour from the SAME crop, accession and experiment, including disagreement across years. No screening for cross-year agreement. Missing/ambiguous rows and experiments with unknown year reported separately. Temporal evaluation is retrospective; published source and marginal distributions already seen.',
    predict='Only trials from strictly earlier calendar years. For other-accession crop counts and other-accession crop plus early hue counts, exclude this accession from training. Include a test row only when >=10 earlier usable other-accession observations exist. Predict its mature hue by maximum count, ties by fixed English basic-colour ordering. Add the most frequent earlier mature hue of the identical accession when available, with ties resolved by crop-plus-early probabilities then fixed order. Report by crop and previously seen/unseen identity, each question retains the training counts, predictions and true late colour. Multiple observations are accession by experimental trial; tracking an individual fruit is unavailable.',
    test='Primary: same-accession history versus other-accession crop-plus-early on repeat accessions: pooled observation-weighted difference >0.10, >=30 accessions and >=8 current trials, 99% cluster bootstrap lower >0 separately clustered on accession and on experiment. Secondary: on new accessions compare crop-plus-early vs only crop. No inference about Qwen or the entire world population.')
def read(p):return json.loads(p.read_bytes())
def freeze(token):
    checked_dir(DEST,64*2**20,operation='真实品种跨年份预测预注册');client=Client(token_file=token)
    hist=[]
    for key,v in [('method',METHOD),('q','跨年'),('q','品种果皮'),('q','物种花色'),('q','maturity')]:
        r=client.request('/runs?'+urlencode({key:v,'limit':20}));hist.append(dict(key=key,query=v,total=r['total'],ids=[x['id'] for x in r['items']]))
    assert hist[0]['total']==0
    save(DEST/'history.json',hist);src=read(OUT/'source-summary.json');new=[];missing=Counter()
    with gzip.open(OUT/'paired-source-cells.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line);yr=src['years'][r['crop']][r['experiment']]
            if not str(yr).isdigit() or len(str(yr))!=4:missing['unknown date']+=1;continue
            if not (r['early'] and r['late'] and r['early']['colour'] and r['late']['colour']):
                missing['missing or ambiguous stage']+=1;continue
            new.append(dict(case_id='/'.join((r['crop'],r['id'],r['experiment'])),family_id=r['id'],prompt='Predict mature surface hue for '+r['id']+' from observations preceding '+str(yr),year=int(yr),**r))
    assert len({r['case_id'] for r in new})==len(new)
    qp=DEST/'questions.jsonl';write_lines(qp,new)
    save(DEST/'material.json',dict(sources=read(OUT/'cgn-sources.json'),excluded=missing,eligible=len(new),exposure=RULE['unit']))
    ref=read(OUT/'plan.json');h=file_sha(qp);code=file_sha(ENTRY)
    acq=ref['acquisition']|dict(model_id='CGN public crop observations (CPU reference only)',model_snapshot=digest(read(OUT/'cgn-sources.json')),tokenizer_sha256=digest('not applicable; CGN trait codes'),precision='categorical observations and FP64 summary',
        inputs_sha256=h,questions_file_sha256=h,entrypoint_sha256=code,code_sha256=code,environment_sha256=digest(runtime_identity()),generation=dict(script_args=['measure'],new_forward=False),capture=dict(targets=[],layers=['external field observation'],readouts=['mature fruit colour in subsequent trial'],boundary='External categorical reference, no neural measurements'))
    plan=ref|dict(title='同一真实品种往年观测对以后成熟果色的预测：整年份时序复核',objective='在不读取同年或未来试验的条件下，同一材料过去的果色能否解释物类与早期颜色未解释的差异？',hypothesis='重复材料的往年记录能改善下一独立年份预测。',principle=RULE['predict'],criteria=RULE['test'],alternatives='种质材料内部有变异、年份与记录方法不同或作物基本色先验足够。',
        dataset=ref['dataset']|dict(id='cgn-field-trial-categorical-history',case_count=len(new),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=digest([(r['case_id'],r['year']) for r in new]),exposure=RULE['unit']),
        acquisition=acq,entrypoint_sha256=code,execution_args=['measure'],analysis=dict(method_version=METHOD,selection=RULE|dict(material=file_sha(DEST/'material.json')),code_sha256=code,scoring_sha256=digest(RULE),required_artifact_roles=['questions','results','case_results']))
    validate_plan(plan);save(DEST/'plan.json',plan);print(len(new),dict(missing),digest(plan))

def best(c):return min(COLORS,key=lambda k:(-c[k],COLORS.index(k)))
def summarize(rows,mode):
    if not rows:return dict(n=0,passed=False)
    target,base=('accession','early_crop') if mode=='repeat' else ('early_crop','crop_only')
    clusters={}
    for field in ('id','experiment'):
        groups=defaultdict(lambda:[0,0])
        for r in rows:
            key=r['crop']+'/'+r[field];groups[key][0]+=1;groups[key][1]+=int(r[target]==r['target'])-int(r[base]==r['target'])
        arr=np.array(list(groups.values()));rng=np.random.default_rng(314404)
        boots=[]
        for _ in range(100):
            sums=arr[rng.integers(0,len(arr),(128,len(arr)))].sum(1);boots.extend(sums[:,1]/sums[:,0])
        clusters[field]=dict(n=len(groups),ci99=np.quantile(boots,[.005,.995]).tolist())
    hits={k:sum(r[k]==r['target'] for r in rows) for k in ('crop_only','early_crop','accession')};n=len(rows);eff=(hits[target]-hits[base])/n
    return dict(n=n,hits=hits,delta=eff,clusters=clusters,passed=eff>.10 and clusters['id']['n']>=30 and clusters['experiment']['n']>=8 and all(g['ci99'][0]>0 for g in clusters.values()))

def measure():
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);plan=read(qp.parent/'protocol.json');w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),64*2**20,operation='品种跨年预测')
    assert plan['entrypoint_sha256']==file_sha(ENTRY) and plan['dataset']['content_sha256']==file_sha(qp) and plan['analysis']['selection']['material']==file_sha(DEST/'material.json')
    qs=[json.loads(x) for x in qp.read_bytes().splitlines()];byyear=defaultdict(list)
    for q in qs:byyear[q['year']].append(q)
    crop=defaultdict(Counter);early=defaultdict(Counter);ident=defaultdict(Counter);id_early=defaultdict(Counter);rr=[]
    for yr,items in sorted(byyear.items()):
        for q in items:
            c,k=q['crop'],q['id'];a=q['early']['colour'];b=q['late']['colour'];total=crop[c]-ident[c,k];conditioned=early[c,a]-id_early[c,k,a]
            row=dict(case_id=q['case_id'],id=k,crop=c,experiment=q['experiment'],year=yr,early=a,target=b)
            if sum(total.values())<10:row['missing']='fewer than 10 other-accession observations in earlier years'
            else:
                b0=best(total);b1=best(conditioned) if conditioned else b0;ac=ident[c,k]
                b2=min(COLORS,key=lambda v:(-ac[v],-conditioned[v],COLORS.index(v))) if ac else b1
                row.update(crop_only=b0,early_crop=b1,accession=b2,past_prior=dict(total),past_conditional=dict(conditioned),past_accession=dict(ac),repeat=bool(ac),counterexample=b2!=b)
            rr.append(row)
        for q in items:
            c,k=q['crop'],q['id'];a=q['early']['colour'];b=q['late']['colour']
            for counter in (crop[c],early[c,a],ident[c,k],id_early[c,k,a]):counter[b]+=1
    usable=[r for r in rr if not r.get('missing')];summary={}
    for which in ('all','pepper','eggplant','tomato'):
        for mode in ('repeat','new'):
            summary[which+'/'+mode]=summarize([r for r in usable if (which=='all' or r['crop']==which) and r['repeat']==(mode=='repeat')],mode)
    write_lines(w/'case_results.jsonl',rr)
    save(w/'conclusion.json',dict(state='completed',run=read(qp.parent/'review.json')['server_run_id'],eligible=len(qs),predicted=len(usable),summary=summary))
    for name in ('history.json','material.json'):shutil.copyfile(DEST/name,w/name)
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role='reproducibility',retention='important') for n in ('history.json','material.json')]))
    print('Scored',len(usable),'of',len(qs),'field trials',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='measure':measure()
