"""Test class-conditioned colour distributions on entire held-out images."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha,digest,validate_plan

OUT=ROOT/'tests/gpt5/result/real_object_color_atlas_v1'
ENTRY=Path(__file__).resolve()
RULES=dict(
    split='BLAKE2s decimal image_id, first 8 hex digits modulo 5; hold out bucket 0. Independent units for uncertainty are image IDs. Treat photographer/collection biases separately.',
    scoring='One count per (image_id,object_id), unit mass divided over annotated basic colors. Exact gray/grey normalization inherited. At most one supplied synset for conditional predictor. Compare training global distribution, per-synset training counts shrunk by 11 global pseudo-observations, and mean softmax of Qwen eleven scores across two frozen naming prompts. Target is an annotated colour drawn uniformly from the labels of this photo object. Log loss in nats, fractional top1. Report predictions on exactly the same labelled instances and image-cluster uncertainty; never infer the colour of a specific unseen object with certainty.',
    scope='Photographs can repeat objects, synsets can merge different everyday meanings, photo-subset membership used whole-corpus counts. Snapshot and candidate selection inherited. No new model forward. Support and quality of public labels limit extrapolation to unseen concepts.',
)
METHOD='real-object-color-photo-holdout.v1'


def read(path):
    return json.loads(path.read_bytes())


def counts_by_image(path,colors):
    cache={}
    with gzip.open(path,'rt',encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            iid=int(r['image_id'])
            if iid not in cache:
                cache[iid]=int(hashlib.blake2s(str(iid).encode()).hexdigest()[:8],16)%5==0
            if not r['synsets'] or '|' in r['synsets']:
                continue
            labels=tuple(colors.index(c) for c in r['basic_colors'].split('|'))
            yield iid,cache[iid],r['synsets'],labels


def measure(w,source,photo,colors):
    counts=defaultdict(lambda:np.zeros(11))
    cases=Counter();global_counts=np.zeros(11);train_images=set();held_images=set()
    for iid,held,s,labels in counts_by_image(photo,colors):
        if held:
            held_images.add(iid)
            continue
        train_images.add(iid)
        cases[s]+=1
        for c in labels:
            counts[s][c]+=1/len(labels);global_counts[c]+=1/len(labels)
    prior=global_counts/global_counts.sum()
    assert not train_images & held_images and all(prior>0)
    model=defaultdict(list);questions=[];seen_questions=set()
    for line in (source/'case_results.jsonl').read_bytes().splitlines():
        r=json.loads(line)
        if r['source']=='VG':
            raw=np.asarray(r['scores']);p=np.exp(raw-raw.max());model[r['family_id']].append(p/p.sum())
            if r['family_id'] not in seen_questions:
                seen_questions.add(r['family_id'])
                questions.append(dict(case_id=r['family_id'],input=r['noun'],source='VG',target='held-out photo color distribution'))
    assert all(len(v)==2 for v in model.values())
    model={s:np.mean(v,axis=0) for s,v in model.items()}
    dist={s:(v+11*prior)/(v.sum()+11) for s,v in counts.items()}
    # Aggregating by image and sense preserves the independent sampling unit and gives an exact numerator.
    test=defaultdict(Counter)
    for iid,held,s,labels in counts_by_image(photo,colors):
        if held:
            for c in labels:test[iid,s][c]+=1/len(labels)
    by_image=defaultdict(lambda:np.zeros(7))
    by_sense=defaultdict(lambda:np.zeros(7))
    all_scores=np.zeros(5);evaluated=0;novel=Counter()
    cache={}
    for (iid,s),mass in test.items():
        if s not in cache:
            preds=[prior,dist.get(s,prior)]
            if s in model:preds.append(model[s])
            cache[s]=[(int(np.argmax(p)),-np.log(np.maximum(p,1e-12))) for p in preds]
        n=sum(mass.values()); stats=[n]
        for top,neglog in cache[s]:
            stats += [mass.get(top,0),sum(weight*neglog[c] for c,weight in mass.items())]
        all_scores+=stats[:5]
        if s not in counts:novel[s]+=n
        if len(stats)==7:
            by_image[iid]+=stats;by_sense[s]+=stats;evaluated+=n
    def summary(vec):
        return {k:dict(fractional_top1=float(vec[i]/vec[0]),logloss_nats=float(vec[i+1]/vec[0])) for k,i in [('global',1),('photo_class',3),('model',5)] if i<len(vec)}
    def ci(a,j,k):
        # Cluster sandwich interval for a ratio of totals, clustering all differences in the same photo.
        total=a[:,0].sum(); d=a[:,j]-a[:,k]; est=d.sum()/total
        se=math.sqrt(len(a)/(len(a)-1)*np.sum((d-est*a[:,0])**2))/total
        return [float(est-1.96*se),float(est+1.96*se)]
    a=np.stack(list(by_image.values()))
    detail=[dict(case_id=s,heldout_instances=round(v[0]),training_instances=cases[s],results=summary(v)) for s,v in sorted(by_sense.items())]
    with (w/'case_results.jsonl').open('w',encoding='utf-8') as f:
        for r in detail:f.write(json.dumps(r)+'\n')
    # Emit all per-image numerators so uncertainty and every comparison can be recomputed.
    np.savez_compressed(w/'image-scores.npz',image_ids=np.array(list(by_image)),scores=a)
    result=dict(total_conditional_train_instances=sum(cases.values()),total_conditional_test_instances=round(all_scores[0]),
                all_conditional=summary(all_scores),train_images=len(train_images),test_images=len(held_images),
                matched_instances=round(evaluated),matched_images=len(a),matched_senses=len(detail),matched=summary(a.sum(axis=0)),
                model_minus_global_top1_ci95=ci(a,5,1),model_minus_photo_class_top1_ci95=ci(a,5,3),
                model_minus_global_logloss_ci95=ci(a,6,2),model_minus_photo_class_logloss_ci95=ci(a,6,4),
                test_only_senses=len(novel),test_only_instances=round(sum(novel.values())),mean_color_prior=prior.tolist())
    return result


def run(record,token):
    client=Client(token_file=token)
    parent=read(record/'review.json')['server_run_id']
    source=Path(read(record/'review.json')['scratch'])
    receipt=client.request('/runs/'+parent+'/receipt?verify=true')
    if not receipt['readback_verified'] or receipt['receipt_sha256']!=read(source/'server-receipt.json')['receipt_sha256']:
        raise ValueError('Parent not verified')
    for name in ['photo-instances.tsv.gz','case_results.jsonl','external-inventory.json','protocol.json','questions.jsonl']:
        if file_sha(source/name)!=next(a['sha256'] for a in receipt['artifacts'] if a['name']==name):
            raise ValueError('Readback/source mismatch '+name)
    old=read(source/'protocol.json')
    plan=old|dict(title='真实照片中的物体颜色：按整张照片留出检验物类先验与 Qwen 命名',
                  objective='对未参与统计的照片，只知道物类能预测多少颜色，Qwen 对该物类的偏好是否优于统一猜色？',
                  principle=RULES['scoring'],hypothesis='物类增强跨照片预测；模型相对全局先验有增益，但置信度可能过强。',
                  alternatives='统一猜色已足够，或问法中的模型偏好与照片标注对不上。',criteria=RULES['split']+' '+RULES['scoring'],
                  analysis=dict(method_version=METHOD,selection=RULES,code_sha256=file_sha(ENTRY),scoring_sha256=digest(RULES),
                                required_artifact_roles=['questions','case_results','results']),entrypoint_sha256=file_sha(ENTRY),execution_args=['analyze'])
    validate_plan(plan)
    rid='object-photo-'+digest(plan)[:22]
    w=checked_dir(OUT/rid,96*2**20,operation='按完整照片留出复核')
    lookup=client.request('/runs?'+urlencode(dict(method=METHOD,limit=50)))
    if lookup['total']:
        if any(r['id']==rid and r['archive_state']=='server_verified' for r in lookup['items']):return
        raise ValueError('Existing method needs review')
    pf=client.preflight(plan)
    if not any(m['run_id']==parent and m['suggestion']=='reuse_acquisition' for m in pf['matches']):
        raise ValueError('Missing parent')
    save(w/'preflight.json',pf);save(w/'registration.json',client.start(pf,rid,'analysis_only','复用全部原回答；首次按整张照片封存，比较已知物类对真实拍摄实例的颜色命中和概率误差，按照片估计不确定性。',parent))
    save(w/'protocol.json',plan);shutil.copyfile(ENTRY,w/'test.py');shutil.copyfile(source/'questions.jsonl',w/'questions.jsonl')
    save(w/'reproducibility.json',dict(parent=parent,receipt=receipt['receipt_sha256'],code=file_sha(ENTRY)))
    report=dict(run=rid,parent=parent,state='failed')
    try:
        report.update(measure(w,source,source/'photo-instances.tsv.gz',read(source/'external-inventory.json')['colors']))
        report['state']='completed'
    except Exception as exc:
        report['error']=repr(exc)
    (w/'output.log').write_text(json.dumps(report,ensure_ascii=False),encoding='utf-8')
    save(w/'conclusion.json',report)
    roles={'test.py':'script','protocol.json':'protocol','questions.jsonl':'questions','reproducibility.json':'reproducibility','output.log':'log',
           'conclusion.json':'results','case_results.jsonl':'case_results','image-scores.npz':'evidence'}
    save(w/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in roles.items() if (w/n).exists()]))
    ack=client.submit(rid,w/'archive-files.json',report['state'],json.dumps(report))
    save(OUT/'photo-readback.json',dict(run=rid,receipt=ack['receipt_sha256'],verified=ack['readback_verified'],evidence=ack['evidence_status'],parent=parent,path=str(w)))
    if report['state']!='completed':raise RuntimeError(report['error'])
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
