"""Score frozen Qwen colour rankings against positive and negative labels on the same photographed object."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import sys
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from dual_name_identity_colour import ROOT, Client, checked_dir, digest, file_sha, read, save, validate_plan, write
from fresh_identity_view import render

BASE=ROOT/'tests/gpt5/result'
OUT=BASE/'vaw_colour_polarity_v1'
PARENT=BASE/'routine-work/run-8gjenu06'
RID='routine-run-8gjenu06-1795707297832178900'
ENTRY=Path(__file__).resolve()
REV='3a4ebffc5e8194d19a77f51d846c2cd47c477d13'
URL=f'https://raw.githubusercontent.com/adobe-research/vaw_dataset/{REV}/'
METHOD='photo-colour-explicit-negative.v1'
WHY='复用同一物名两种问法已存的 Qwen 色词分数。在同一张照片、同一个物体上，比较肯定色与明确否定色的排序，并保留未知色，检验物名能解释哪些实例差异。'
RULE={
 'unit':'Use all VAW official val (calibration only) and test objects. Train neither a new model nor a lexical matcher. Match only lowercased trimmed exact object names from earlier VG Qwen prompts, with one sense and both frames. No singularisation. Keep colour-cued names flagged. Map grey to gray only. Positive/negative labels are explicit; unknown is never negative. Keep contradictory records and exclude them. Repeated instance IDs or overlap of val/test images exclude affected test cases. Old VG uses the same source photos: report image overlap, not independent photography.',
 'baseline':'For each colour and noun in val estimate positive/(positive+negative) with 11 pseudo-observations of its global per-colour val rate (global Beta(1,1)). Score every test instance against the identical explicitly labelled pairs for global, name prior, Qwen wording 1 and wording 2. Pair score is 1, 0.5, 0 by direction. Each instance gets one vote irrespective of its number of pairs. Separately tally globally top ranked of 11 explicitly positive, negative or unknown. Save raw rankings, instance IDs and labels for all matching instances, and coverage of all names/instances.',
 'gate':'For a claim of incremental identity prediction require at least 30 object names and 300 distinct test images with both polarities, and on the SAME instances average Qwen minus both baselines >=.05 for EACH wording, with 99% two-sided image-cluster bounds above zero. Also report equal-name means and errors. No new causal finding or unseen-name claim from this analysis; if gate fails no model edits, preserve examples and raw values. This is a secondary analysis using published images, not a blind new photo collection.'}

def register(token):
    checked_dir(OUT,600*2**20,operation='照片正负颜色原值研究')
    cl=Client(token_file=token)
    hits=[]
    for k,v in [('method',METHOD),('q','VAW'),('q','明确否定色'),('q','照片色分布'),('q','绿灰选词')]:
        res=cl.request('/runs?'+urlencode({k:v,'limit':50}))
        hits.append(dict(term=v,total=res['total'],runs=[dict(id=r['id'],title=r.get('title') or r.get('plan',{}).get('title'),reason=r.get('reason')) for r in res['items']]))
    ack=cl.request('/runs/'+RID+'/receipt?verify=true')
    assert ack['readback_verified'] and not ack['missing_core_roles'] and not hits[0]['total']
    files={r['name']:r['sha256'] for r in ack['artifacts']}
    for name in ['case_results.jsonl','questions.jsonl','external-inventory.json','photo-instances.tsv.gz']:
        assert files[name]==file_sha(PARENT/name)
    save(OUT/'history.json',dict(hits=hits,parent=RID,receipt=ack['receipt_sha256'],files=files,new_validation=WHY))
    print([(r['term'],r['total']) for r in hits],flush=True)
    questions=[dict(case_id=stage,role=role,url=URL+'data/'+stage+'.json') for stage,role in [('val','frequency calibration'),('test','paired evaluation')]]
    write(OUT/'questions.jsonl',questions)
    p=read(PARENT/'protocol.json')
    sha=file_sha(ENTRY);qsha=file_sha(OUT/'questions.jsonl')
    p.update(title='真实照片中明示有色和明示无色的同实例选词排序',objective=WHY,principle=RULE['baseline'],hypothesis='两种问法的模型排序均能超出按物名统计的实物先验。',alternatives=RULE['unit'],criteria=RULE['gate'],entrypoint_sha256=sha,
             dataset=dict(id='vaw-author-val-test',revision=REV,case_count=2,content_sha256=qsha,split_manifest_sha256=digest(questions),exposure=RULE['unit']))
    p['acquisition']=p['acquisition']|dict(code_sha256=sha,inputs_sha256=qsha,seed=3177,
           capture=dict(layers=['archived output'],readouts=['11 colour scores by wording','author val and test explicit labels'],boundary='reuse native output, no new model forward'),generation=dict(model_forward=False))
    p['analysis']=dict(method_version=METHOD,code_sha256=sha,scoring_sha256=digest(RULE),selection=dict(rules=RULE,revision=REV,parent_case_hash=files['case_results.jsonl'],history=file_sha(OUT/'history.json')),required_artifact_roles=['questions','case_results','results','evidence'])
    validate_plan(p);pf=cl.preflight(p);save(OUT/'preflight.json',pf);save(OUT/'protocol.json',p)
    assert not any(r.get('suggestion')=='reuse_results' for r in pf['matches'])
    save(OUT/'registration.json',cl.start(pf,'vaw-colour-'+digest(p)[:21],'new_acquisition',WHY,RID))

def acquire():
    assert file_sha(ENTRY)==read(OUT/'protocol.json')['entrypoint_sha256']
    assert read(OUT/'registration.json')['state']=='running'
    manifest={}
    for name in ['LICENSE.md','data/val.json','data/test.json']:
        dest=OUT/Path(name).name
        if not dest.exists():
            with urlopen(URL+name,timeout=45) as response:
                data=response.read(90*2**20+1)
            if len(data)>90*2**20:raise ValueError('Source exceeded frozen storage estimate')
            if name.endswith('.json'):assert isinstance(json.loads(data),list)
            temp=dest.with_suffix('.part');temp.write_bytes(data);temp.replace(dest)
        manifest[name]=dict(url=URL+name,bytes=dest.stat().st_size,sha256=file_sha(dest))
        print('source',name,manifest[name]['bytes'],flush=True)
    save(OUT/'source.json',manifest)

def names_and_scores():
    index=defaultdict(lambda:defaultdict(dict))
    for line in (PARENT/'case_results.jsonl').open(encoding='utf8'):
        r=json.loads(line)
        if r['source']=='VG':
            index[r['noun'].strip().lower()][r['family_id']][r['frame']]=r
    return {n:next(iter(s.values())) for n,s in index.items() if len(s)==1 and set(next(iter(s.values())))=={0,1}}

def hues(values,colors):
    labels={'gray' if w=='grey' else w for w in values}
    return sorted(colors.index(w) for w in labels if w in colors)

def score_order(scores,pos,neg):
    return sum(float(scores[a]>scores[b])+.5*float(scores[a]==scores[b]) for a in pos for b in neg)/(len(pos)*len(neg))

def assess():
    import csv,gzip
    assert file_sha(ENTRY)==read(OUT/'protocol.json')['entrypoint_sha256']
    src=read(OUT/'source.json')
    assert all(file_sha(OUT/Path(n).name)==obj['sha256'] for n,obj in src.items())
    models=names_and_scores();colors=read(PARENT/'external-inventory.json')['colors']
    val=read(OUT/'val.json');test=read(OUT/'test.json')
    for population in (val,test):
        for record in population:
            record['image_id']=int(record['image_id'])
            record['instance_id']=int(record['instance_id'])
    val_images={r['image_id'] for r in val};test_images={r['image_id'] for r in test}
    with gzip.open(PARENT/'photo-instances.tsv.gz','rt',encoding='utf8',newline='') as stream:
        old_images={int(r['image_id']) for r in csv.DictReader(stream,delimiter='\t')}
    total=np.zeros((2,len(colors)));by_name=defaultdict(lambda:np.zeros_like(total))
    vcount=Counter(r['instance_id'] for r in val);tcount=Counter(r['instance_id'] for r in test)
    for r in val:
        n=r['object_name'].strip().lower();p=hues(r['positive_attributes'],colors);m=hues(r['negative_attributes'],colors)
        if set(p)&set(m) or vcount[r['instance_id']]!=1:continue
        for pol,slots in enumerate([p,m]):
            total[pol,slots]+=1;by_name[n][pol,slots]+=1
    prior=(total[0]+1)/(total.sum(axis=0)+2)
    cases=[];img=defaultdict(list);byname=defaultdict(list);reasons=Counter();items=defaultdict(list);top=[Counter(),Counter()]
    for r in test:
        n=r['object_name'].strip().lower();iid=r['image_id'];idx=r['instance_id'];p=hues(r['positive_attributes'],colors);m=hues(r['negative_attributes'],colors)
        missing=next((reason for condition,reason in [(n not in models,'missing exact two-frame Qwen name'),(iid in val_images or idx in vcount,'overlap calibration'),(tcount[idx]!=1,'duplicate instance'),(bool(set(p)&set(m)),'conflicting polarity'),(not p or not m,'missing explicit positive or negative colour')] if condition),None)
        row=dict(case_id=str(idx),image=iid,name=n,pos=p,neg=m,missing=missing)
        if n in models:
            model=models[n];cal=by_name[n];scores=[prior,(cal[0]+11*prior)/(cal.sum(axis=0)+11),model[0]['scores'],model[1]['scores']]
            row.update(qwen_ids=[model[f]['case_id'] for f in (0,1)],lexical=model[0]['lexical'])
            if not missing:
                w=[score_order(sc,p,m) for sc in scores];img[iid].append(w);byname[n].append(w);row['paired']=w
                for f in (0,1):
                    h=int(np.argmax(scores[f+2]));top[f]['positive' if h in p else 'negative' if h in m else 'unknown']+=1
                if len(items[n])<20:items[n].append(row)
        reasons[missing or 'scored']+=1;cases.append(row)
    write(OUT/'case_results.jsonl',cases)
    model_values={n:dict(sense=v[0]['family_id'],qwen=[v[f]['scores'] for f in (0,1)],cases=[v[f]['case_id'] for f in (0,1)],val_hits=by_name[n].tolist()) for n,v in models.items()}
    save(OUT/'rankings.json',dict(colors=colors,global_hits=total.tolist(),models=model_values))
    vecs=np.array([np.sum(v,axis=0) for v in img.values()]);counts=np.array([len(v) for v in img.values()]);ng=len(counts)
    contrasts=[];means=None;macro=None
    if ng:
        means=(vecs.sum(0)/counts.sum()).tolist();macro=np.mean([np.mean(v,axis=0) for v in byname.values()],axis=0).tolist()
        for f in [2,3]:
            for b in [0,1]:
                d=vecs[:,f]-vecs[:,b];mu=float(d.sum()/counts.sum())
                err=math.sqrt(ng/(ng-1)*float(((d-mu*counts)**2).sum()))/counts.sum() if ng>1 else None
                ci=[mu-2.5758293*err,mu+2.5758293*err] if err is not None else None
                contrasts.append(dict(frame=f-2,baseline=['global','name'][b],delta=mu,ci99=ci))
    summary=dict(run=read(OUT/'registration.json')['id'],state='completed',val=len(val),test=len(test),test_images=len(test_images),same_source_photos=len(test_images&old_images),calibration_overlap=len(val_images&test_images),model_names=len(models),scored_images=ng,scored_names=len(byname),counts=dict(reasons),mean=means,macro=macro,contrasts=contrasts,top=[dict(v) for v in top],gate=ng>=300 and len(byname)>=30 and all(r['delta']>=.05 and r['ci99'][0]>0 for r in contrasts))
    save(OUT/'conclusion.json',summary)
    points=[]
    for n,li in sorted(items.items()):
        pts=[]
        for row in li:
            for pol,slots in enumerate([row['neg'],row['pos']]):
                for h in slots:pts.append([row['image'],pol,h,f"VAW {row['case_id']} · {colors[h]} · "+('肯定' if pol else '明确否定')+f" · Qwen 两问原分数 {models[n][0]['scores'][h]:.3f} / {models[n][1]['scores'][h]:.3f}"])
        points.append(dict(id=n,name=n,aliases=[],points=pts,text=f"作者测试集内有 {len(byname[n])} 个可评分实例。预览文件顺序中前 20 个；逐例表保留全部。色号和正负标签为注释原值。"))
    if not points:
        points=[dict(id='scope',name='可评分实例',aliases=[],points=[[0,0,0,'符合正负标注与原题匹配的实例数为 0']],text='没有同时满足条件的原值，图中仅为容量计数。')]
    render(OUT,points,'同一照片物体的肯定色和明确否定色',['照片 ID','明确否定 0 ／ 肯定 1','色号'])
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='collect':acquire();assess()
