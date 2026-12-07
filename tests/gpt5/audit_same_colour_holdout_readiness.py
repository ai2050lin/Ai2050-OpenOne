"""Check the approved same-answer holdout material before any GPU work."""

from collections import Counter, defaultdict
from pathlib import Path
import re
import shutil
from urllib.parse import urlencode

from audit_frozen_colour_answer_transfer import verified
from audit_same_colour_answer_paths import OUT as PRIOR
from colour_lab_missing_acquisition_audit import CENTER, COLORS, MODEL, RESULT, SOURCES, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, lines, read, readback, save, validate_plan
from frozen_request_capacity import WORDNET, name_key, taxonomy
from run_colour_lab_site_capture import BASE, assert_closed
from unaided_colour_memory import CUES


OUT = BASE/'same-colour-approved-readiness'
METHOD = 'unaided-same-colour-new-family-readiness.v1'
RUN = 'unaided-same-colour-new-family-readiness-v1'
APPROVED = PRIOR/'新家族预测与原生干预-待审批.md'
FILES = {
    'same_answer':(PRIOR,('questions.jsonl','conclusion.json','protocol.json')),
    'human':(RESULT/'typical_photo_conflict_v1',('materials.jsonl','conclusion.json')),
    'german':(RESULT/'german_english_colour_reference_v1',('case_results.jsonl','conclusion.json')),
    'perry':(RESULT/'published_name_colour_capacity_v1',('case_results.jsonl','conclusion.json')),
    'historical_capacity':(RESULT/'frozen_request_new_family_v1',('case_results.jsonl','conclusion.json')),
    'botany':(RESULT/'fresh_flower_names_v1',('species.json','conclusion.json')),
    'atlas':(RESULT/'routine-work/run-8gjenu06',('questions.jsonl','conclusion.json')),
    'main':(SOURCES['main'],('questions.jsonl',)), 'cue':(SOURCES['cue'],('questions.jsonl',)),
}
FRAMES = (
    ('An observer is describing an ordinary example of the thing called ', '. Consider its appearance in ordinary daylight. What is its usual {a}? Give just one lowercase English word.'),
    ('In an exercise on everyday appearance, the named subject is ', '. Picture a normal example under ordinary light. Report its typical {a} with one English word.'),
)
GATES = {'budget_gpu_seconds':[120,1200,1440], 'same_answer_requires_at_least_distinct_families':64,
         'preflight_shape_disjoint_pairs_min':24, 'reference_mode_min':.60,'reference_margin_min':.20,
         'max_families':512,'no_model_outcomes_used':True,'no_original_confirmations_or_v3':True}


def flower_discovery(path):
    # This versioned material audit publishes only discovery metadata to this analysis.
    # Do not ingest the old reserved roster or any model observation.
    from json import JSONDecoder
    decoder = JSONDecoder()
    raw = path.read_text(encoding='utf-8')
    if not raw.startswith('[') or not raw.endswith(']'):
        raise ValueError('Botanical public source material format changed')
    # Flat top-level objects have only a nested refs dict and string arrays.
    rows = re.finditer(r'\{(?:[^{}"]|"(?:\\.|[^"\\])*"|\{[^{}]*\})*\}',raw)
    keep = [decoder.decode(m[0]) for m in rows if re.search(r'"stage"\s*:\s*"discovery"',m[0])]
    if len(keep)!=read(path.parent/'conclusion.json')['groups']['discovery']['n']:
        raise ValueError('Incomplete discovery-only metadata')
    return keep


def ref_pass(ref):
    x=ref.get('raw',{}); source=ref['source']
    if ref['colour'] not in COLORS:
        return False
    if source=='CoDa':
        return x['share']>=.60 and x['lead']>=.20
    if source=='memory':
        return not x['uncertain'] and x['documented_min']=='8/11'
    if source=='Kim':
        return x['group']=='S' and x['term_share']>=.60
    return not x.get('uncertain',False) and (x.get('agreement') or 0)>=60


def tokenize(tokenizer,noun):
    layout=[]
    for before,after in FRAMES:
        seqs=[]
        for attr in ('color','shape'):
            prompt=before+noun+after.format(a=attr)
            chat=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            enc=tokenizer(chat,add_special_tokens=False,return_offsets_mapping=True)
            lower=chat.index(prompt)+len(before); upper=lower+len(noun)
            span=[i for i,(a,b) in enumerate(enc.offset_mapping) if a<upper and b>lower]
            seqs.append((enc.input_ids,span))
        a,s=seqs[0]; b,t=seqs[1]
        diff=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
        if len(a)!=len(b) or len(a)+8>80 or not s or s!=t or len(diff)!=1 or diff[0]<=s[-1]+1:
            return None
        if [tokenizer.decode([v[diff[0]]]).strip() for v in (a,b)]!=['color','shape']:
            return None
        layout.append((len(s),s[-1],diff[0],len(a)-1))
    return layout


def exposure_graph():
    nouns,exceptions,attributes=taxonomy()
    atlas=lines(FILES['atlas'][0]/'questions.jsonl')
    extra=[q for key in ('main','cue','same_answer') for q in lines(FILES[key][0]/'questions.jsonl')]
    exposure={name_key(q['noun']) for q in atlas+extra}
    senses={nouns.get(n.replace(' ','_')) for n in exposure}-{None}
    sense_parents={p for s in senses for p in attributes[s][1]}
    tails={n.split()[-1] for n in exposure if n}
    for n in tuple(tails): tails.update(exceptions.get(n,()))
    for q in lines(FILES['historical_capacity'][0]/'case_results.jsonl'):
        if q.get('other_prompts') or q.get('historical_family_members'):
            exposure.add(name_key(q['name']))
    return nouns,exceptions,attributes,exposure,senses,sense_parents,tails


def screen():
    from transformers import AutoTokenizer

    nouns,exceptions,attrs,old,old_senses,old_parents,old_tails=exposure_graph()
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    candidates=defaultdict(list)
    for r in lines(FILES['human'][0]/'materials.jsonl'):
        for v in r['human']:
            if ref_pass(v):
                name=name_key(r['name']); candidates[name].append({'source':v['source'],'colour':v['colour'],'id':v['id'],
                      'mode':'direct_reference','scope':v.get('scope'),'cue':r['cue']})
    for r in lines(FILES['perry'][0]/'case_results.jsonl'):
        if r['hue'] in COLORS and (r['reported_pct'] or 0)>=60:
            candidates[name_key(r['name'])].append({'source':'Perry Table 2','colour':r['hue'],'mode':'direct_reference'})
    for r in lines(FILES['german'][0]/'case_results.jsonl'):
        if r['valid_label'] and r['german_color'] in COLORS and (r['agreement_pct'] or 0)>=60:
            candidates[name_key(r['name'])].append({'source':'German palette','colour':r['german_color'],'mode':'generous_external_reference'})
    flowers=flower_discovery(FILES['botany'][0]/'species.json')
    for r in flowers:
        if r['previous_family'] or not r['wn_offset']:
            continue
        candidates[name_key(r['name'])].append({'source':'botanical cross-index','colour':r['color'], 'mode':'generous_external_reference',
             'taxon':r['taxon'],'family':r['family'],'wordnet':r['wn_offset'],'scope':'flower','source_labels':r['refs']})
    records=[]
    for name,refs in sorted(candidates.items()):
        key=name.replace(' ','_'); head=name.split()[-1]
        sense=nouns.get(key) or next((nouns[w] for w in exceptions.get(key,()) if w in nouns),None)
        known_botany={r['wordnet'] for r in refs if 'wordnet' in r}
        sense=sense or (next(iter(known_botany)) if len(known_botany)==1 else None)
        category,parents=attrs.get(sense,(None,[]))
        colours={r['colour'] for r in refs}
        botany={r['family'] for r in refs if r['source']=='botanical cross-index'}
        reasons=[]
        if name in old or any(name_key(w) in old for w in exceptions.get(key,())):
            reasons.append('historical_literal_or_inflection')
        if sense in old_senses:
            reasons.append('historical_wordnet_sense')
        if set(parents)&old_parents or {head,*exceptions.get(head,())}&old_tails:
            reasons.append('historical_parent_or_head_family')
        if category is None:
            reasons.append('unverified_wordnet_category')
        if len(colours)!=1:
            reasons.append('conflicting_external_colour')
        if any(c in name for c in CUES if len(c)>=4) or any(r.get('cue') for r in refs):
            reasons.append('name_has_colour_cue')
        mode='direct_reference' if any(r['mode']=='direct_reference' for r in refs) else 'generous_external_reference'
        layout=tokenize(tokenizer,name) if not reasons else None
        if layout is None and not reasons:
            reasons.append('readout_alignment_failed')
        # Preserve original scope as a qualification requirement. Upper bounds are allowed to ignore it.
        records.append({'name':name,'category':category,'sense':sense,'family_parents':parents,'family_head':head,
                        'botanical_families':sorted(botany),'sources':refs,'mode':mode,'colours':sorted(colours),
                        'positions':layout,'exclusions':reasons})
    return records,len(old),len(flowers)


def upper_bound(rows):
    # Ignoring the requirement for unique semantic families can only raise the ceiling.
    buckets=defaultdict(Counter)
    for r in rows:
        buckets[r['category'],tuple(tuple(x) for x in r['positions'])][r['colours'][0]]+=1
    return sum(min(sum(c.values())//2,sum(c.values())-max(c.values())) for c in buckets.values())


def finish(center,archive):
    roles={'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
           'runtime.log':'log','approval.md':'reproducibility','centre-search.json':'reproducibility','preflight.json':'reproducibility',
           'registration.json':'reproducibility','sources.json':'reproducibility',Path(__file__).name:'script'}
    manifest=OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':r,'retention':'core'} for n,r in roles.items()]})
    receipt=archive.submit(RUN,manifest,'completed','已批准方案的材料准入核对，GPU 未启动。')
    if not receipt['readback_verified'] or receipt['archive_state']!='server_verified':
        raise ValueError('Private archive not verified')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],flush=True)


def run():
    center,archive=Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if (OUT/'conclusion.json').is_file():
        if not (OUT/'readback.json').is_file():
            finish(center,archive)
        return
    checked_dir(OUT,128*2**20,operation='无档案颜色独立留出集材料核验')
    history=[]
    for k,s in [('method',METHOD),('q','同答异真值'),('q','典型色'),('q','花色'),('q','异色物对'),('q','新家族')]:
        p=archive.request('/runs?'+urlencode({k:s,'limit':200}))
        if len(p['items'])!=p['total']:
            raise ValueError('Centre search incomplete')
        history.append({'key':k,'term':s,'matches':[(r['id'],r['plan']['analysis']['method_version']) for r in p['items']]})
    if history[0]['matches']:
        raise ValueError('Duplicate material audit')
    source={k:verified(archive,path,names) for k,(path,names) in FILES.items()}
    base=read(PRIOR/'protocol.json'); permit={'approval':'user approved 2+20+24 and stop if material insufficient',
         'proposal_sha256':file_sha(APPROVED),'wordnet_sha256':file_sha(WORDNET/'wordnet.zip'),'approved_gates':GATES,
         'tokenizer_sha256':file_sha(MODEL/'tokenizer.json'),'draft_frames_for_capacity_only':FRAMES}
    if permit['tokenizer_sha256']!=base['acquisition']['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from approved snapshot')
    plan=base|{'title':'无档案同答一对一错 · 已批准方案的独立题族与形状物对准入',
               'criteria':'先核对外部颜色参照、已登记名称和语义家族，找不足的必要容量。通过前无 GPU，无任何锁箱替补。'}
    plan['analysis']=base['analysis']|{'method_version':METHOD,'code_sha256':file_sha(Path(__file__)),
        'scoring_sha256':digest(permit),'selection':{'source':source,'permit':permit,'only_material_audit':True}}
    validate_plan(plan)
    if any(OUT.iterdir()):
        raise ValueError('Material readiness directory already contains an attempt')
    shutil.copyfile(APPROVED,OUT/'approval.md')
    shutil.copyfile(Path(__file__),OUT/Path(__file__).name)
    shutil.copyfile(PRIOR/'questions.jsonl',OUT/'questions.jsonl')
    save(OUT/'protocol.json',plan);save(OUT/'centre-search.json',history);save(OUT/'sources.json',source)
    pf=archive.preflight(plan)
    if not any(r['run_id']==source['same_answer']['run_id'] and 'same_acquisition_key' in r['reasons'] for r in pf['matches']):
        raise ValueError('Cannot identify historical acquisition anchor')
    save(OUT/'preflight.json',pf)
    reg=archive.start(pf,RUN,'analysis_only','复用既有研究的来源、身份、曝光登记和 tokenizer，检查新独立材料是否达到获批方案。',source['same_answer']['run_id'])
    save(OUT/'registration.json',reg)
    if reg['plan_sha']!=digest(plan):
        raise ValueError('Live registered plan differs')
    rows,exposed,flowers=screen()
    allowed=[r for r in rows if not r['exclusions']]
    direct=[r for r in allowed if r['mode']=='direct_reference']
    status={'candidates':len(rows),'underlying_literal_exposure_names':exposed,'botanical_discovery_rows_consulted':flowers,
            'direct_after_known_exclusions':len(direct),'optimistic_all_after_known_exclusions':len(allowed),
            'direct_shape_pair_upper_bound':upper_bound(direct),'optimistic_shape_pair_upper_bound_at_draft_layout':upper_bound(allowed),
            'exclusion_counts_multi':dict(Counter(x for r in rows for x in r['exclusions'])),
            'confirmed_independent_families':None,'model_forwards':0,'gpu_seconds':0,
            'freeze_ready':False,'execution_status':'stopped_at_material_readiness'}
    save(OUT/'case_results.json',rows);save(OUT/'conclusion.json',status)
    (OUT/'runtime.log').write_text('CPU reference and layout check complete. No GPU stages were started.\n',encoding='utf-8')
    print(status,flush=True)
    finish(center,archive)


if __name__=='__main__':
    run()
