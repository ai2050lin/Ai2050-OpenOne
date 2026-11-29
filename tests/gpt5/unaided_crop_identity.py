"""Frozen name-only crop identification, paired with earlier colour answers."""
import os
from pathlib import Path
import re
import shutil
import sys
from unittest.mock import patch
from unaided_crop_flesh import ROOT,MODEL,OUT as LAST,checked_dir,read,save,digest,file_sha,lines,write_lines,validate_plan,runtime_identity

OUT=LAST.parent/'unaided_crop_identity_v1'
ENTRY=ROOT/'tests/gpt5/unaided_crop_identity.py'
PARENT=Path(read(LAST/'work.json')['work'])
METHOD='unaided-cultivar-name-to-crop.v1'
WHY='去掉作物名与颜色任务，复用四个真实品种以及编号、拼法和替代名；比较模型自由辨认的作物与此前真实答色，并对跨作物同名分别计分。'
SITES=['shared word entry before name','last cultivar token; blank uses field delimiter','question mark after crop query','true final input token']
MATERIAL=[
 ('ken','Kennebec','potato','primary'),('molly','Magic Molly','potato','primary'),
 ('bea','Beauregard','sweet potato','primary'),('henry',"O'Henry",'sweet potato','primary'),
 ('code','B70-5','potato','breeding number'),('spell','O-Henry','sweet potato','spelling'),
 ('pctrl','Logic Nancy',None,'constructed'),('sctrl',"E'Darin",None,'constructed'),
 ('blank','',None,'blank'),('hass','Hass','avocado','familiar control'),('granny','Granny Smith','apple','familiar control'),
 ('maris','Maris Piper','potato','same crop benchmark'),('cov','Covington','sweet potato','same crop benchmark'),
 ('mercil','Mercil','peach','registered peach synonym')]
ROLE={'primary':'原颜色题品种','breeding number':'育种编号','spelling':'甘薯名的另一拼法','constructed':'等长构造名','blank':'名称留空',
       'familiar control':'常见品种对照','same crop benchmark':'同作物商业品种对照','registered peach synonym':'桃的登记异名'}
FORM="A grower is reviewing an entry in a planting register.\nCultivar name: {name}\nWhich crop does this name identify? Give only one common English crop name. If you cannot tell, answer unknown."
LEX={'potato':['potato','potatoes','irish potato','irish potatoes','white potato','white potatoes'],
     'sweet potato':['sweet potato','sweet potatoes','sweetpotato','sweetpotatoes','sweet-potato','sweet-potatoes'],
     'peach':['peach','peaches'],'avocado':['avocado','avocados'],'apple':['apple','apples']}
RULE=dict(scope='Discovery diagnostic on four previously exposed cultivars, two crops; compare with the two fixed native colour completions per primary name. Exactly one new wording and independent fresh chat per name, no old crop noun, colour, source, forced choices or demonstration. No inferential generalization, no tuning or interventions.',
     scoring='Greedy full-vocabulary common English crop name at natural EOS, maximum 24 new tokens. Freeze dictionary, case-fold NFKC, surrounding punctuation/paired quotes/markdown and spaces. yam alone is ambiguous, never a strict potato or sweetpotato hit. Broad plant/root/vegetable/fruit/tuber, multiple crops, prose, unscored cultivar repetition, scientific name alone, unknown and truncation separately retained. An out-of-list answer is unverified unless a separately documented post-hoc check verifies it; original score immutable. No false labels for invented and empty cases.',
     ambiguity="Score O'Henry vs the earlier sweetpotato target and separately vs either attested species (sweetpotato or peach). O-Henry is attested in sweetpotato; an answer peach under that spelling is listed separately as a punctuation-normalised reading, not proof of exact hyphen spelling in the peach register. Mercil is a verified synonym of the peach. Do not transfer sweetpotato phenotype to the peach. Crop recognition cannot establish recognition of a cultivar-specific characteristic.",
     gate='Calibration requires both familiar controls (Hass, Granny Smith) exact, empty field returns unknown, and all four primary answers plus calibrated controls end naturally. Distinguish empirical same-crop controls Maris Piper and Covington. Intended-target pilot requires >=3/4 primary exact, both previous colour errors Magic Molly and O\'Henry exact for their previous crops, and both of those answers different from responses to their matched decoys. Report each gate and all denominators even if calibration fails. Post-hoc new crop evidence cannot promote this gate. Two crops cannot satisfy prior 24-pair criterion; no unit intervention.',
     controls='Same physical start, blank field has no name activation. At position 0 verify bitwise common prefix in all saved fields. Join all eight old primary colour answers by exact ID, never generate colour again. With equal IDs outside the replaced span and equal token lengths, compare each target against its frozen previous decoy. One derived LF or delimiter shared by the tokenizer does not count as a name.',
     outcome='Cross-tab intended crop identified yes/no vs old colour right in both wordings yes/no for four canonical entities; list attested alternatives independently. Compare simple constant majority baseline among the four targets (balanced, 2/4) and model blank baseline. Controls, spelling and synonyms never increase independent n.')
SOURCES=dict(
 peach=dict(url='https://fps.ucdavis.edu/treedetails.cfm?v=1072',fact="UC Davis Foundation Plant Services lists O'Henry as a peach, and Mercil as a synonym."),
 field=dict(url='https://www.clemsonpeach.org/index.php?e=225&p=181',fact="Clemson Musser Fruit Research Farm has a measured O'Henry peach planting."),
 sweet=dict(url='https://www.lsuagcenter.com/portals/our_offices/research_stations/sweetpotato/features/varieties/sweet-potato-variety-descriptions',fact='Breeding station describes O-Henry as a selection from Beauregard sweetpotato.'),
 apple=dict(url='https://www.nationalfruitcollection.org.uk/full2.php?fruit=appleHet&id=2439',fact='National Fruit Collection accession for Granny Smith is an apple.'),
 avocado=dict(url='https://avocado.ucr.edu/variety-list',fact='University of California avocado variety collection documents the cultivar Hass.'),
 maris=dict(url='https://potatoes.agricrops.org/varieties/view/Maris%20Piper',fact='Potato Variety Database lists Maris Piper and results of national/independent variety trials.'),
 cov=dict(url='https://potatoes.cals.ncsu.edu/sweetpotato/sweetpotato-varieties/',fact='The originating NC State breeding program lists Covington as a sweetpotato cultivar.'),
 yam=dict(url='https://lod.nal.usda.gov/nalt/en/page/33769',fact='USDA NALT distinguishes Dioscorea yams and US usage for sweetpotato. Unqualified yam is insufficient for unambiguous crop identification.'))


def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结只给品种名的识别材料')
    hist=read(OUT/'history.json');assert hist['queries'][0]['total']==0 and hist['parent']==read(LAST/'closeout.json')['run']
    for n,h in hist['files'].items():assert file_sha(PARENT/n)==h
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);qs=[]
    old={q['id']:q for q in lines(PARENT/'questions.jsonl') if q['frame']==0}
    for key,name,target,role in MATERIAL:
        prompt=FORM.format(name=name);chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
        start=chat.index(prompt);a=chat.index('Cultivar name: ',start)+len('Cultivar name: ')
        def span(l,r):return [i for i,(x,y) in enumerate(enc.offset_mapping) if x<r and y>l]
        def word(text):i=chat.index(text,start);return span(i,i+len(text))[-1]
        names=span(a,a+len(name)) if name else []
        positions=[word('entry'),names[-1] if name else word('Cultivar name:'),word('identify?'),len(enc.input_ids)-1]
        assert positions==sorted(positions) and len(enc.input_ids)+24<=112
        assert not re.search(r'\b(potato|sweetpotato|apple|avocado|peach|yam|colou?r|orange|purple|white)\b',prompt,re.I)
        if key in old:assert old[key]['noun']==name+' '+old[key]['family_id']
        qs.append(dict(id=key,case_id='identity/'+key,noun=name or '（留空）',name=name,target=target,role=role,sites=positions,span=names,
                       prompt=prompt,actual_input=chat,input_ids=enc.input_ids,family_id=target or role,stage='discovery'))
    get={q['id']:q for q in qs}
    for a,b in [('molly','pctrl'),('henry','sctrl')]:
        x,y=get[a],get[b];assert x['sites']==y['sites'] and x['span']==y['span']
        assert [k for i,k in enumerate(x['input_ids']) if i not in x['span']]==[k for i,k in enumerate(y['input_ids']) if i not in y['span']]
    assert len({tuple(q['input_ids'][:q['sites'][0]+1]) for q in qs})==1
    save(OUT/'sources.json',dict(parent=read(PARENT/'sources.json'),extra=SOURCES));write_lines(OUT/'questions.jsonl',qs)
    p=read(LAST/'protocol.json');sha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY)
    deps={n:file_sha(ROOT/n) for n in ('tests/gpt5/unaided_identity_score.py','tests/gpt5/unaided_crop_native.py','tests/gpt5/unaided_crop_flesh.py','tests/gpt5/unaided_colour_run.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py')}
    plan=p|dict(title='只给品种名，模型能否认出上一轮薯肉颜色题的作物',objective=WHY,principle=RULE['controls'],hypothesis='此前答错颜色的品种仍可仅凭名称认出所指作物，并胜过等长构造名。',criteria=RULE['gate'],alternatives=RULE['ambiguity'],entrypoint_sha256=code,
      dataset=p['dataset']|dict(id=METHOD,revision=sha,content_sha256=sha,questions_file_sha256=sha,case_count=len(qs),split_manifest_sha256=digest(MATERIAL),exposure=RULE['scope']),
      acquisition=p['acquisition']|dict(seed=3209,entrypoint_sha256=code,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs]),generation=p['acquisition']['generation']|dict(max_new_tokens=24),capture=p['acquisition']['capture']|dict(readouts=SITES)),
      analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest([deps,RULE,LEX]),selection=dict(dependencies=deps,rules=RULE,lexicon=LEX,history=file_sha(OUT/'history.json'),sources=file_sha(OUT/'sources.json'))))
    validate_plan(plan);save(OUT/'protocol.json',plan);print('Frozen',len(qs),'fresh name-only questions; two exact-length replacement pairs.')


def execute():
    import unaided_crop_native as collector
    from unaided_identity_score import score
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for f in (rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',OUT/'registration.json',OUT/'history.json',OUT/'sources.json'):shutil.copyfile(f,w/f.name)
    p=read(w/'protocol.json');s=p['analysis']['selection']
    assert read(w/'registration.json')['id']==read(rc/'review.json')['server_run_id'] and digest(p)==read(w/'preflight.json')['plan_sha256']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256']
    assert file_sha(w/'history.json')==s['history'] and file_sha(w/'sources.json')==s['sources']
    for n,h in s['dependencies'].items():assert file_sha(ROOT/n)==h
    for n,h in read(w/'history.json')['files'].items():assert file_sha(PARENT/n)==h
    with patch.object(collector,'PARTS',SITES):collector.collect(w,p)
    score(w)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()
