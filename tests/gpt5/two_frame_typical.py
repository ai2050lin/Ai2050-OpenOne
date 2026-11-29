"""Registered reference-first comparison of two natural, answer-free English prompts."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import os
import re
import shutil
import sys
from two_frame_history import BASE, D, DUAL, PREVIOUS, TYP, ALT, SURVEY, EXTRA, METHOD, TITLE, WHY, ROOT, Client, read, save, checked_dir, file_sha
from unaided_colour_memory import MODEL, FRAMES, CUES, WORDNET, WN_SHA, COLORS, lines, write_lines, validate_plan, digest, runtime_identity
from within_class_colour import taxonomy, normalized
from unaided_colour_aliases import SENSES

ENTRY=Path(__file__).resolve()
RULES=dict(
    frame='Use both published Phase 3294 English chat frames in the same Qwen3-14B snapshot, native BF16, greedy, no thinking, actual [8,80] kernels and cap eight including EOS. Original complete and truncated answers at this cap reused unchanged. Only missing exact prompts run, plus two pre-chosen historical sentinels (one of each frame for the same name). All human and historical labels outside model input. No answer choices or colour-bearing names. No exclusive colon condition.',
    identity='Start from every row of the open sealed 3534 survey. Same strong unique whole-object basic human norm and thresholds as parent. Exclude explicit colour cue incl 3294 cue list, ambiguous name, known unresolved part/state review and instance senses. Accept unique physical WordNet noun sense or previously reviewed whole-object SENSES entry, exactly one direct hypernym. For existing CoDa prompts with survey CoDa data require matching source id. Keep every reason and strong source, plus other unselected sources. No photo mode used. A human norm need not be the colour of a particular instance.',
    family='Build connected components on exact sense, immediate hypernym, last normalized word and old 3294 family when available. Choose one representative by lowest digest([3258,name]) before exposure to answers. All other eligible names reported secondarily. Split families by exposure to the old panels, and by hash for descriptive discovery/replication; old names/material are not blind and newly run exact prompts are not necessarily previously unseen identities. No fitting or tuning on outputs.',
    endpoint='First require EOS and a single English basic colour (including frozen gray/grey and wrappers) on BOTH wordings under existing bilingual parser; all indeterminate, unclear, lists and truncated answers counted and retained. Stable discordance when those two colours coincide and both differ from the human mode. Report stable human agreement, stable disagreement, differing wordings and unresolved; primary denominator all selected family representatives. Binomial exact 95% Clopper-Pearson intervals conditional on the family sampling assumption, plus finite observed bounds treating unresolved in either direction; no general population prevalence claims. Need at least 18 discordant family representatives before a separate 18-family dissociation test; no mechanism inference here. Independent 24 near-class pairs for object knowledge unchanged.',
    extra='Independently retain old 3305 lineage English-question/English-answer two-wording EOS strings on matching identity. Check those as secondary, no replacement of primary and no addition of independent families. Exact prompt and token alignment to 3294, snapshot, dose-free natural run, both sentinel ID sequences, first 11 scores and four-site B20/B39 fields exactly matching to combine. If calibration fails, report incompatibility without pooling or relaxing tolerance.',
)
def freeze(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    from transformers import AutoTokenizer
    hist=read(D/'history.json');assert hist['queries'][0]['total']==0
    for folder in (TYP,BASE,*ALT):
        for name,h in hist['parents'][folder.name]['files'].items():
            assert file_sha(folder/name)==h
    assert file_sha(WORDNET/'wordnet.zip')==WN_SHA
    idx,syn,canon,_=taxonomy();physical=idx['physical_entity.n.01']
    @lru_cache(None)
    def is_physical(off):
        return off==physical or any(is_physical(p) for p in syn[off][1])
    materials=lines(TYP/'materials.jsonl')
    assert file_sha(TYP/'materials.jsonl')==read(TYP/'material-seal.json')['sha']
    names={r['name'] for r in materials};offsets=defaultdict(set)
    for off,(words,*_) in syn.items():
        for w in words:
            k=normalized(w)
            if k in names:offsets[k].add(off)
    old={(q['noun'],q['frame']):q for q in lines(BASE/'questions.jsonl')}
    alternates={};survey_names=set()
    for folder in ALT:
        for q in lines(folder/'questions.jsonl'):
            if q.get('ask','English')=='English' and q['language']=='English':
                alternates[q['noun'],q['frame']]=(folder.name,q['case_id'])
    for folder in (SURVEY,EXTRA):survey_names.update(q['noun'] for q in lines(folder/'questions.jsonl'))
    reviewed={r['name'] for r in read(TYP/'scope-review.json')['reviews'] if not r['admitted']}
    panel=[];excluded=[]
    for r in materials:
        n=r['name'];mode=r['human_mode'];scope=SENSES.get(n);ofs=offsets[n]
        reasons=[]
        if not mode:reasons.append('人类典型色不足或强调查不一致')
        if r['cue'] or any(c in n for c in CUES) or not re.fullmatch('[a-z]+(?:[ -][a-z]+)*',n):reasons.append('词形或显性色彩线索')
        if n in reviewed or (scope and scope[1]!='whole'):reasons.append('先前核对的物义、部位或状态待限定')
        off=next(iter(ofs)) if len(ofs)==1 else idx.get(scope[0]) if scope and scope[1]=='whole' else None
        if off is None or not is_physical(off):reasons.append('缺确定实物名词义项')
        if off and (len(syn[off][1])!=1 or syn[off][3]):reasons.append('缺唯一直接上位家族')
        prior=old.get((n,0))
        coda={x['id'] for x in r['human'] if x['source']=='CoDa' and x['strong']}
        if coda and prior and prior['id'] not in coda:reasons.append('人类数据条目与旧题身份不一致')
        if reasons:
            excluded.append(dict(name=n,reference=mode,reasons=reasons));continue
        par=syn[off][1][0];tags=['sense/'+off,'parent/'+par,'tail/'+n.split()[-1]]
        if prior: tags.append('old/'+prior['family_id'])
        panel.append(dict(noun=n,R=mode,human=r['human'],offset=off,sense=canon[off],definition=syn[off][2],
            direct_parent=canon[par],tags=tags,old_family=prior['family_id'] if prior else None,
            prior_frame=bool(prior),surveyed=n in survey_names,alt=[alternates.get((n,f)) for f in range(2)]))
    blocks=[]
    for r in panel:
        tags=set(r['tags']);members=[r]
        for block in list(blocks):
            if tags&block[0]:
                tags.update(block[0]);members.extend(block[1]);blocks.remove(block)
        blocks.append((tags,members))
    for _,members in blocks:
        family=digest(sorted(r['noun'] for r in members))[:16]
        rep=min(members,key=lambda r:digest([3258,r['noun']]))
        exposure='已见主问法的家族' if any(r['prior_frame'] for r in members) else '本批主问法新增家族'
        for r in members:r.update(family_id=family,primary=r is rep,exposure=exposure,
              split='discovery' if int(family[:6],16)%2==0 else 'replication')
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qq=[]
    for r in panel:
        for f,(pre,suf) in enumerate(FRAMES):
            name=r['noun'];prompt=pre+name+'.'+suf
            chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True);a=chat.index(prompt)+len(pre);b=a+len(name)
            span=[i for i,(x,y) in enumerate(enc.offset_mapping) if x<b and y>a];period=span[-1]+1
            assert enc.offset_mapping[period]==(b,b+1) and len(enc.input_ids)+8<=80
            oldq=old.get((name,f))
            if oldq:assert oldq['input_ids']==enc.input_ids and oldq['actual_input']==chat and oldq['span']==span
            qq.append(dict(case_id='typ-'+digest(name)[:14]+'-'+str(f),noun=name,expected=r['R'],category=r['direct_parent'],family_id=r['family_id'],
                 frame=f,stage=r['split'],input_ids=enc.input_ids,actual_input=chat,prompt=prompt,span=span,
                 sites=[span[0]-1,span[-1],period,len(enc.input_ids)-1],parent_id=oldq['case_id'] if oldq else None))
    anchor=min([r['noun'] for r in panel if r['prior_frame']],key=lambda x:digest([3258,'calibration',x]))
    missing=[q for q in qq if not q['parent_id']];anchors=[q for q in qq if q['noun']==anchor]
    assert len(blocks)>=18 and missing and len(anchors)==2
    write_lines(D/'items.jsonl',panel);write_lines(D/'excluded.jsonl',excluded);write_lines(D/'panel.jsonl',qq)
    write_lines(D/'questions.jsonl',anchors+missing)
    mat=dict(objects=len(panel),families=len(blocks),source_names=len(materials),strong=sum(bool(r['human_mode']) for r in materials),
             old_questions=len(qq)-len(missing),missing_questions=len(missing),anchors=[q['case_id'] for q in anchors],
             sha={n:file_sha(D/n) for n in ['items.jsonl','excluded.jsonl','panel.jsonl','questions.jsonl']})
    save(D/'material-seal.json',mat)
    p=read(BASE/'protocol.json');qh=mat['sha']['questions.jsonl'];entry=file_sha(ENTRY)
    deps={n:file_sha(ENTRY.with_name(n)) for n in ['two_frame_history.py','two_frame_measure.py','unaided_colour_run.py','unaided_colour_memory.py','unaided_bilingual_score.py','unaided_colour_aliases.py','real_object_color_atlas.py']}
    deps['tests/glm5/kv_bf_q14.py']=file_sha(ROOT/'tests/glm5/kv_bf_q14.py')
    plan=p|dict(title=TITLE,objective=WHY,principle=RULES['frame'],hypothesis='有些物义在两种无提示英文问法下都会稳定报同一个与人类强典型色相反的基本色。',criteria=RULES['endpoint'],alternatives=RULES['identity'],entrypoint_sha256=entry,
       dataset=p['dataset']|dict(id=METHOD,revision=qh,case_count=len(missing)+2,content_sha256=qh,questions_file_sha256=qh,split_manifest_sha256=mat['sha']['items.jsonl'],exposure=RULES['family']),
       acquisition=p['acquisition']|dict(questions_file_sha256=qh,inputs_sha256=digest([q['input_ids'] for q in anchors+missing]),entrypoint_sha256=entry,code_sha256=digest(deps),environment_sha256=digest(runtime_identity())),
       analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=deps['two_frame_measure.py'],selection=dict(rules=RULES,dependencies=deps,choices=p['analysis']['selection']['choices'],seal=file_sha(D/'material-seal.json'),history=file_sha(D/'history.json'),wordnet=WN_SHA)))
    validate_plan(plan);save(D/'protocol.json',plan);c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=c.start(pf,'two-frame-'+digest(plan)[:18],'new_acquisition',WHY);save(D/'registration.json',reg)
    shutil.copyfile(ENTRY,D/'test.py');print(reg['id'],mat,flush=True)

def run():
    from unittest.mock import patch
    checked_dir(D,3*2**30,operation=TITLE)
    for key,sub in [('TMP','tmp'),('TEMP','tmp'),('TORCHINDUCTOR_CACHE_DIR','tmp/inductor'),('TRITON_CACHE_DIR','tmp/triton')]:
        p=D/sub;p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
    import unaided_colour_run as runner
    from two_frame_measure import evaluate
    if not (D/'native.json').exists():
        with patch.object(runner,'D',D),patch.object(runner,'ENTRY',ENTRY):runner.collect()
    evaluate()

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':run()
