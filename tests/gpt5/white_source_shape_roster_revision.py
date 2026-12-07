"""Repair the white discovery roster with separately labelled scene-photo references."""

from pathlib import Path
import shutil
from urllib.parse import quote

from audit_named_colour_senses import lexicon
from frozen_request_capacity import taxonomy
from green_source_shape_technical import CENTER,TOKEN_FILE,MDL,Center,Client,checked_dir,digest,file_sha,read,save,parent_receipt,assert_closed,readback,validate_plan,write_questions
from colour_community_coverage_audit import ATLAS, stream
from white_source_shape_referent_audit import OUT as PRIOR,RELATIONS
from white_green_source_shape_roster import OUT as DRAFT,BEHAVIOR,build


OUT=PRIOR.parent/'white_source_shape_roster_revision_v1'
METHOD='qwen14-white-source-shape-roster-revision.v1'
RUN='qwen14-white-source-shape-roster-revision-v1'
PROPOSAL='白色四臂校准-修订题单与待审批预算.md'
PHOTO='photo-classes.jsonl'
# These are physical senses, selected without using the new questions' model outputs.
BACKFILL=(('mozzarella','mozzarella.n.01','07854184','Uncoloured cheese typical appearance; rind or additives are outside scope.'),
          ('tofu','bean_curd.n.01','07709881','Plain bean-curd food; avoid extrapolating to cooked or seasoned products.'),
          ('porcelain','porcelain.n.01','03984234','Porcelain ware appearance in the source photos, including the base surface. Decorated ware can vary.'),
          ('bandage','bandage.n.01','02785648','Soft wound dressing, not the wound or other body part. Commercial surface colours can vary.'),
          ('lamp shade','lampshade.n.01','03637318','Shade component, not light emitted or the bulb. Attached but not independent of light bulb; conservatively check overlap.'),
          ('surge protector','surge_suppressor.n.01','04364160','Whole electrical line-protection device, not a generic outlet. Observed case colour only.'),
          ('styrofoam','styrofoam.n.01','14595933','Solid polymer foam, distinguish the material from bubbles and generic foam.'),
          ('teacup','teacup.n.01','04397452','Physical cup only; a measure of tea is another use of the bare name. Check the explicit source ID and hold if it disagrees.'))
BLOCK_IF_PRESENT={'lamp shade':('light bulb',),'styrofoam':('foam',),'teacup':('porcelain',)}


def prepare(archive):
    search={}
    for term in (METHOD,'白色四臂修订','白色同词'):
        arg='method' if term==METHOD else 'q'
        hits=archive.request(f'/runs?{arg}='+quote(term)+'&limit=200')
        if hits['total']!=len(hits['items']):
            raise ValueError('Incomplete archive query')
        search[term]=[row['id'] for row in hits['items']]
    if search[METHOD]:
        raise ValueError('Exact proposal revision analysis already exists')
    sources={PRIOR:('protocol.json','questions.jsonl','case_results.json','conclusion.json'),
             DRAFT:('protocol.json','case_results.json','discovery-roster.jsonl','白色行为校准-待审批.md'),
             ATLAS:('protocol.json',PHOTO),BEHAVIOR:('protocol.json','materials.json')}
    refs={k.name:parent_receipt(archive,k,v) for k,v in sources.items()}
    source=refs[PRIOR.name]['run_id']
    assert refs[PRIOR.name]['status']=='current_center_verified'
    save(OUT/'centre-search.json',{'records':search,'parents':refs})
    plan=read(PRIOR/'protocol.json')
    if file_sha(MDL/'tokenizer.json')!=plan['acquisition']['tokenizer_sha256']:
        raise ValueError('Wrong tokenizer')
    rules={'parents':refs,'explicit_candidates':BACKFILL,'related_parts':BLOCK_IF_PRESENT,'same_geometry_and_budget':True,
           'photo_only_min_images':8,'photo_only_min_white_share':.75,'discovery_only':True,
           'scope':'Retain unflagged prior rows, then add five separately annotated visible-instance reference families. No use of newly generated answers.'}
    plan.update(title='白色四臂修订题单：独立物义与照片补位',objective='补齐当前 43 个已过词义预审的发现家族，保持原冻结门。',
        principle='按已经存档的照片类别、精确词义标识和独立家族补位，分开记录两类来源。',
        hypothesis='可以在新模型运行前恢复 48 组分词对齐的白色发现材料。',
        alternatives='多义、部位或样本外外观造成不可靠的照片典型色。',criteria=rules['scope'])
    plan['analysis'].update(method_version=METHOD,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(rules),selection=rules)
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    shutil.copyfile(PRIOR/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(Path(__file__),OUT/Path(__file__).name)
    check=archive.preflight(plan)
    save(OUT/'preflight.json',check)
    assert any(r['run_id']==source and 'same_acquisition_key' in r['reasons'] for r in check['matches'])
    reg=archive.start(check,RUN,'analysis_only','已将初版白色材料缺口补位。此登记是 CPU 审计，GPU 行为提案仍待审批。',source)
    assert reg['plan_sha']==digest(plan)
    save(OUT/'registration.json',reg)


def packet_rows(tok,noun,sid,source,wordings):
    for frame,phrases in enumerate(wordings):
        p=build(tok,noun,'white',frame,tuple(phrases))
        if p is None or any(len(v['input_ids'])+12>96 for v in p.values()):
            return None
        if frame==0:
            rows=[]
        rows.extend({'case_id':f'white-{sid}-{frame}-{arm}','source_scope':source,'noun':noun,'family_id':sid,
                      'frame':frame,'arm':arm,'colour':'white'}|v for arm,v in p.items())
    return rows


def audit():
    from transformers import AutoTokenizer

    tok=AutoTokenizer.from_pretrained(MDL,local_files_only=True,trust_remote_code=False)
    kept=[r for r in read(PRIOR/'case_results.json')['review'] if not r['review_flags']]
    assert len(kept)==43
    wordings=read(BEHAVIOR/'materials.json')['wordings']
    photos=stream(ATLAS/PHOTO)
    image={(r['noun'],r['id']):r for r in photos}
    index,_=lexicon()
    _,_,attrs=taxonomy()
    used={f'id:{r["sense"]}' for r in kept} | {f'parent:{p}' for r in kept for p in r['parents']}
    prior_nouns={r['noun'] for r in kept}
    rows=[]
    trials=[]
    for r in kept:
        p=packet_rows(tok,r['noun'],r['sense'],'existing_referenced_open_atlas',wordings)
        assert len(p)==8
        rows.extend(p)
    added=0
    for noun,reference,sid,scope in BACKFILL:
        ref=image.get((noun,reference))
        lemma,_,order=reference.split('.')
        offsets=index.get(lemma,())
        matched_sid=offsets[int(order)-1] if len(offsets)>=int(order) else None
        parents=attrs[sid][1]
        keys={f'id:{sid}'} | {f'parent:{p}' for p in parents}
        p=packet_rows(tok,noun,sid,'vg_visible_instances_supplement',wordings)
        if matched_sid!=sid:
            state='photograph_sense_does_not_match_physical_referent'
        elif ref is None or ref['images']<8 or ref['label'][9]<.75:
            state='photograph_reference_insufficient'
        elif noun in prior_nouns or bool(keys&used) or any(x in prior_nouns for x in BLOCK_IF_PRESENT.get(noun,())):
            state='overlap_or_material_part_collision'
        elif p is None:
            state='unmatched_token_geometry'
        elif added==5:
            state='reserved_not_frozen'
        else:
            state='added'
            rows.extend(p)
            used.update(keys)
            prior_nouns.add(noun)
            added+=1
        trials.append({'noun':noun,'vg_synset':reference,'sense':sid,'parents':parents,'scope':scope,'state':state,
                       'image_count':ref['images'] if ref is not None else None,'white_share':ref['label'][9] if ref is not None else None})
    write_questions(OUT/'revised-white-roster.jsonl',rows)
    save(OUT/'case_results.json',{'retained_phase3691':kept,'supplemental_review':trials})
    save(OUT/'conclusion.json',{'retained':len(kept),'photo_supplements':added,'families':len(rows)//8,'inputs':len(rows),
         'candidate_roster_complete':added==5,'proposal_sha256':file_sha(OUT/PROPOSAL),'roster_sha256':file_sha(OUT/'revised-white-roster.jsonl'),
         'gpu_seconds':0,'new_model_results':0,'authorization':'awaiting separate approval, old roster superseded'})
    print([(r['noun'],r['state']) for r in trials],flush=True)


def main():
    checked_dir(OUT,96*2**20,operation='白色四臂修订题单和照片补位')
    c,a=Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(c)
    if not (OUT/'registration.json').exists():
        prepare(a)
    if not (OUT/'conclusion.json').exists():
        audit()
        (OUT/'runtime.log').write_text('Photograph class references and tokenizer only. No CUDA forward.\n',encoding='utf-8')
    roles={'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
           Path(__file__).name:'script','runtime.log':'log'}
    roles.update(dict.fromkeys(('registration.json','centre-search.json','preflight.json','revised-white-roster.jsonl',PROPOSAL),'reproducibility'))
    manifest=OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':role,'retention':'core'} for n,role in roles.items()]})
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else a.submit(
        RUN,manifest,'completed','白色发现材料已复核补位，行为校准待审批。')
    readback(c,OUT,RUN,receipt)
    assert_closed(c)
    print('Revision private readback',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
