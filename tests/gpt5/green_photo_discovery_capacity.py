"""Measure whether archived photo classes can replenish green discovery families."""

from collections import Counter
from pathlib import Path
import re
import shutil

from audit_named_colour_senses import lexicon
from frozen_request_capacity import taxonomy, name_key
from green_source_shape_technical import CENTER,TOKEN_FILE,MDL,Center,Client,checked_dir,digest,file_sha,read,save,parent_receipt,assert_closed,readback,validate_plan
from colour_community_coverage_audit import ATLAS,BEHAVIOR,stream,PALETTE
from white_green_source_shape_roster import OUT as PRIOR,build


OUT=PRIOR.parent/'green_photo_discovery_capacity_v1'
RUN='qwen14-green-photo-discovery-capacity-v1'
METHOD='qwen14-green-photo-discovery-capacity.v1'
PHOTO='photo-classes.jsonl'
RULE={'min_images':8,'min_green_share':.75,'no_uses_of_unopened_model_results':True,
      'identity':'VG synset ordinal must resolve; bare noun or its morphology must map to the same physical sense. Exclude explicit colour cues.',
      'novelty':'Disjoint in name, WordNet noun identity and direct family from all Phase 3689 behaviour cases; then disjoint within these prospects.',
      'geometry':'Both frozen source comparisons use exact existing R/S and C/foil geometry. Counts are prior to separate physical-scope and independent validation.',
      'scope':'Current archived photos only. A failure is a capacity result, not evidence about native recall circuits.'}


def prepare(a):
    query=a.request('/runs?method='+METHOD+'&limit=20')
    if query['total']:
        raise ValueError('Exact photo capacity audit already exists')
    sources={PRIOR:('protocol.json','questions.jsonl','case_results.json','conclusion.json'),
             ATLAS:('protocol.json',PHOTO),BEHAVIOR:('protocol.json','conclusion.json','materials.json')}
    parents={d.name:parent_receipt(a,d,n) for d,n in sources.items()}
    root=parents[PRIOR.name]
    assert root['status']=='current_center_verified'
    save(OUT/'centre-search.json',{'method_matches':query['total'],'parents':parents})
    plan=read(PRIOR/'protocol.json')
    if file_sha(MDL/'tokenizer.json')!=plan['acquisition']['tokenizer_sha256']:
        raise ValueError('Wrong tokenizer snapshot')
    selection={'rules':RULE,'parents':parents}
    plan.update(title='绿色同词回忆与抄写的开放照片新题容量',objective='复查现有照片原料能否绕开绿色旧家族并支持两个同词问法。',
        principle='按照片逐词义、家族、词面颜色提示及 tokenizer 的实际布局筛查。',
        hypothesis='现有图像资料可能为冻结的绿色四臂提供新增物义。',
        alternatives='图片实物、名字含义或相同上位类重复，导致看似充足的材料不能独立比较。',criteria=RULE['identity'])
    plan['analysis'].update(method_version=METHOD,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(selection),selection=selection)
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    shutil.copyfile(PRIOR/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(Path(__file__),OUT/Path(__file__).name)
    check=a.preflight(plan)
    save(OUT/'preflight.json',check)
    assert any(r['run_id']==root['run_id'] and 'same_acquisition_key' in r['reasons'] for r in check['matches'])
    reg=a.start(check,RUN,'analysis_only','绿色旧题不复跑。只审核独立照片词义和分词可供容量。',root['run_id'])
    assert reg['plan_sha']==digest(plan)
    save(OUT/'registration.json',reg)


def audit():
    from transformers import AutoTokenizer
    from unaided_colour_memory import CUES

    tok=AutoTokenizer.from_pretrained(MDL,local_files_only=True,trust_remote_code=False)
    index,lex=lexicon()
    _,orph,attrs=taxonomy()
    control=read(BEHAVIOR/'materials.json')
    old_nouns={r['noun'] for r in control['families']}
    old_ids={r['family'] for r in control['families']}
    old_parents={p for identity in old_ids for p in attrs[identity][1]}
    pool=[r for r in stream(ATLAS/PHOTO) if r['images']>=RULE['min_images'] and r['label'][4]>=RULE['min_green_share']]
    collected=[]
    used=set()
    for raw in sorted(pool,key=lambda r:(-r['label'][4],-r['images'],r['id'])):
        noun=name_key(raw['noun'])
        key=noun.replace(' ','_')
        parsed=re.fullmatch(r'(.+)\.n\.(\d+)',raw['id'])
        offsets=index.get(parsed[1],()) if parsed else ()
        sid=offsets[int(parsed[2])-1] if parsed and 0<int(parsed[2])<=len(offsets) else None
        scope,parents=attrs.get(sid,(None,()))
        exact_names={name_key(a) for a in lex[sid]['synonyms']} if sid else set()
        aliases={name_key(a.replace('_',' ')) for a in orph.get(key,())}
        keys={f'sense:{sid}'} | {f'parent:{p}' for p in parents} | {f'name:{n}' for n in exact_names}
        reasons=[]
        if not sid or not ({noun,*aliases}&exact_names):
            reasons.append('ambiguous_or_different_photo_noun_sense')
        if scope not in {'05','06','08','13','17','19','20','27'} or not parents:
            reasons.append('generic_or_nonphysical_sense')
        if noun in old_nouns or old_nouns&exact_names or sid in old_ids or old_parents&set(parents):
            reasons.append('already_seen_green_family')
        if any(re.search(rf'\b{re.escape(c)}\b',noun) for c in set(CUES)|set(PALETTE)):
            reasons.append('overt_colour_word')
        packet=None
        if not reasons:
            packet=[build(tok,noun,'green',f,tuple(w)) for f,w in enumerate(control['wordings'])]
            if not all(packet) or any(len(arm['input_ids'])+12>96 for frame in packet for arm in frame.values()):
                reasons.append('unaligned_prompt')
        if not reasons and used&keys:
            reasons.append('candidate_family_collision')
        if not reasons:
            used.update(keys)
        collected.append({'noun':noun,'photo_id':raw['id'],'images':raw['images'],'scene_green_share':raw['label'][4],
             'wordnet_sense':sid,'category':scope,'parents':parents,'gloss':lex[sid]['gloss'] if sid else None,
             'screen_rejections':reasons,'still_needs_scope_review':True,'prompt_packet':packet if not reasons else None})
    accepted=[r for r in collected if not r['screen_rejections']]
    summary={'source_rows':len(pool),'screened_new_discovery_materials':len(accepted),
         'by_lexical_category':dict(Counter(r['category'] for r in accepted)),
         'nouns':[r['noun'] for r in accepted],'multi_reason_counts':dict(Counter(k for r in collected for k in r['screen_rejections'])),
         'enough_for_discovery_32':len(accepted)>=32,'accepted_formal_new_families':0,'model_forwards':0,'gpu_seconds':0}
    save(OUT/'case_results.json',{'rows':collected})
    save(OUT/'conclusion.json',summary)
    print(summary,flush=True)


def main():
    checked_dir(OUT,96*2**20,operation='绿色照片独立发现材料容量')
    c,a=Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(c)
    if not (OUT/'registration.json').exists():
        prepare(a)
    if not (OUT/'conclusion.json').exists():
        audit()
        (OUT/'runtime.log').write_text('Verified archival photo inventory and tokenizer. No model observations added.\n',encoding='utf-8')
    roles={'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
           Path(__file__).name:'script','runtime.log':'log'}
    roles.update(dict.fromkeys(('registration.json','centre-search.json','preflight.json'),'reproducibility'))
    manifest=OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':role,'retention':'core'} for n,role in roles.items()]})
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else a.submit(
        RUN,manifest,'completed','正式旧照片已复核同义、家族和布局；没有解封或模型前向。')
    readback(c,OUT,RUN,receipt)
    assert_closed(c)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
