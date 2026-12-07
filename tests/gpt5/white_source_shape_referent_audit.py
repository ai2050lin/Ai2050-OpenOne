"""Verify a white colour roster against the external item's WordNet identity and scope."""

import json
import re
from collections import Counter
from pathlib import Path
import shutil

from audit_named_colour_senses import lexicon
from colour_community_coverage_audit import ATLAS, stream
from green_source_shape_technical import CENTER, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, read, save, parent_receipt, assert_closed, readback, validate_plan
from white_green_source_shape_roster import OUT as PRIOR


OUT=PRIOR.parent/'white_source_shape_referent_audit_v1'
RUN='qwen14-white-source-shape-referent-audit-v1'
METHOD='qwen14-white-source-shape-referent-audit.v1'
NOTES={
    'popcorn':('rebind','Dictionary sense is the corn plant. The likely intended object is popped kernels; preserve the preparation distinction.'),
    'salt':('rebind','Dictionary sense is a generic chemical compound, not ordinary table salt. Confirm intended form and whether the reference supports it.'),
    'cream':('rebind','Dictionary sense is the best members of a group. Food and other concrete senses require independent interpretation of the source item.'),
    'garlic':('scope','The reference may use bulbs or cloves while the registered noun sense describes the plant. Do not treat all parts as white.'),
    'toilet':('rebind','The source/registered gloss denotes a room or building. Verify the intended fixture before changing any colour interpretation.'),
    'saucer':('scope','The mapped sense is based on a circular shape rather than an explicitly identified physical cup saucer.'),
    'powder':('scope','Generic loose-particle material is not an identified substance or product. The item needs an unambiguous scope to serve as a physical reference.'),
    'molding':('rebind','An act of casting is the stored first noun sense. A trim element and a cast object are different possible referents.'),
    'polar bear':('appearance_only','White refers to visual appearance of the coat. Do not infer a single material colour for fur or other body parts.'),
    'swan':('appearance_only','Whole-object typicality votes may describe an adult representative. Plumage changes with age and species.'),
}
RELATIONS=(('tooth','teeth'),('sheep','lamb'),('toilet','toilet bowl','toilet seat'),('snow','snowman'))
SOURCES={
  'wordnet':'https://wordnet.princeton.edu/frequently-asked-questions',
  'polar_bear':'https://www.polarbearsinternational.org/polar-bears/polar-bear-facts/adaptations-characteristics/',
  'swan':'https://www.allaboutbirds.org/guide/trumpeter_Swan/id',
}


def prepare(a):
    search={}
    for f,q in [('method',METHOD),('q','白色物义复核'),('q','白色同词四臂')]:
        from urllib.parse import urlencode
        r=a.request('/runs?'+urlencode({f:q,'limit':200}))
        if r['total']!=len(r['items']):
            raise ValueError('Incomplete archive search')
        search[q]=[x['id'] for x in r['items']]
    if search[METHOD]:
        raise ValueError('Material identity audit already exists')
    source=parent_receipt(a,PRIOR,('questions.jsonl','protocol.json','case_results.json','discovery-roster.jsonl','白色行为校准-待审批.md'))
    atlas=parent_receipt(a,ATLAS,('protocol.json','case_results.jsonl'))
    if source['status']!='current_center_verified':
        raise ValueError('Active roster receipt unavailable')
    save(OUT/'centre-search.json',{'queries':search,'roster':source,'atlas':atlas})
    plan=read(PRIOR/'protocol.json')
    rule={'source':source,'atlas':atlas,'notes':NOTES,'family_relations':RELATIONS,'physical_sources':SOURCES,
          'geometry_only_is_not_eligibility':True,'keep_original_roster':True,
          'scope':'Audit both initial and provisional geometry reserve. Source sense mismatch, physical scope or deterministic familial colliding rows are held before any model run.'}
    plan.update(title='白色同词题单的外部词义与可见部位复核',objective='核对候选首义、照片 source synset 和近家族容量，避免误用裸物名。',
        principle='将词典首项、照片标注词义、典型色判断和属性范围分开记录。',
        hypothesis='纯几何题单在词义和近家族审计后会缩水。',alternatives='以图中物种的具体部位或产品范围而非裸名生效。',criteria=rule['scope'])
    plan['analysis'].update(method_version=METHOD,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(rule),selection=rule)
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    shutil.copyfile(PRIOR/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(Path(__file__),OUT/Path(__file__).name)
    check=a.preflight(plan)
    save(OUT/'preflight.json',check)
    assert any(x['run_id']==source['run_id'] and 'same_acquisition_key' in x['reasons'] for x in check['matches'])
    reg=a.start(check,RUN,'analysis_only','在申请执行前复核白色的所指、部位与家族重叠。',source['run_id'])
    assert reg['plan_sha']==digest(plan)
    save(OUT/'registration.json',reg)


def audit():
    scope=read(PRIOR/'case_results.json')['candidates']
    rows=[r for r in scope if r['color']=='white' and r['screen'] in ('ready','reserve_geometry_eligible')]
    source={r['case_id']:r for r in stream(ATLAS/'case_results.jsonl')}
    index,lex=lexicon()
    used=set()
    out=[]
    for r in rows:
        old=source[r['cases'][0]]
        x=source[r['cases'][1]]
        assert old['family_id']==x['family_id']==r['family_id']
        assert old['source']==x['source']
        wordnet_id=None
        flags=[]
        if old['source']=='VG':
            match=re.fullmatch(r'(.+)\.n\.(\d+)',r['family_id'])
            if match:
                noun,ord_=match.groups()
                offsets=index.get(noun,())
                if 0<int(ord_)<=len(offsets):
                    wordnet_id=offsets[int(ord_)-1]
            if wordnet_id!=r['sense']:
                flags.append('source_sense_mismatch' if wordnet_id else 'source_sense_missing')
        state,note=NOTES.get(r['noun'],('none',''))
        if state in ('rebind','scope'):
            flags.append(state)
        family={f'root:{p}' for p in r['parents']} | {f'sense:{r["sense"]}'}
        family|={f'alias-cluster:{i}' for i,names in enumerate(RELATIONS) if r['noun'] in names}
        if not flags and family&used:
            flags.append('overlapping_family_or_part')
        if not flags:
            used.update(family)
        out.append(r|{'source':old['source'],'source_sense':wordnet_id,'source_gloss':lex[wordnet_id]['gloss'] if wordnet_id else None,
                      'prior_gloss':lex[r['sense']]['gloss'],'source_white_share':old['label'][9],'review_flags':flags,
                      'scope_note':note,'scope_class':state,'eligibility':'recheck' if flags else 'passes_this_lexical_audit_only'})
    summary={}
    for scope in ('ready','reserve_geometry_eligible'):
        q=[r for r in out if r['screen']==scope]
        summary[scope]={'rows':len(q),'flagged':sum(bool(r['review_flags']) for r in q),
            'review_flags':dict(Counter(k for r in q for k in r['review_flags']))}
    save(OUT/'case_results.json',{'review':out,'external_scope_sources':SOURCES})
    save(OUT/'conclusion.json',{'per_original_stage':summary,'unflagged_lexical_ceiling':sum(not r['review_flags'] for r in out),
         'gpu_seconds':0,'model_forwards':0,'official_roster_changed':False,'ready_for_gpu':False})
    print(summary,flush=True)


def main():
    checked_dir(OUT,96*2**20,operation='白色外部词义及近家族审计')
    c,a=Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(c)
    if not (OUT/'registration.json').exists():
        prepare(a)
    if not (OUT/'conclusion.json').exists():
        audit()
        (OUT/'runtime.log').write_text('Completed semantic roster audit; no model was started.\n',encoding='utf-8')
    roles={'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
           Path(__file__).name:'script','runtime.log':'log'}
    roles.update(dict.fromkeys(('registration.json','centre-search.json','preflight.json'),'reproducibility'))
    manifest=OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':role,'retention':'core'} for n,role in roles.items()]})
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else a.submit(
        RUN,manifest,'completed','白色词义与家族材料预审，保留原白名单及反例并暂停原版行为申请的执行准备。')
    readback(c,OUT,RUN,receipt)
    assert_closed(c)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
