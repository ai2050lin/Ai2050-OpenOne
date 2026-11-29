"""Fresh intact berry skin versus the grape-category answer under two attested names."""
import os,shutil,sys
from pathlib import Path
from urllib.parse import urlencode
from unittest.mock import patch
from unaided_pear_margin import ROOT,MODEL,Client,checked_dir,read,save,lines,write_lines,digest,file_sha,validate_plan
from unaided_crop_flesh import runtime_identity
from real_object_color_material import COLORS

ENTRY=ROOT/'tests/gpt5/unaided_grape_names.py'
OUT=ROOT/'tests/gpt5/result/unaided_grape_names_v1'
LAST=OUT.parent/'unaided_pear_margin_v1'
METHOD='unaided-grape-synonym-fresh-skin.v1'
WHY='在另一个作物上测同物两真名的自由辨认和鲜果外皮色，区分真实品种选色、葡萄类别默认及把酒或葡萄干当成果实。'
NAMES=[('thompson','Thompson Seedless','sultanina','green',['sultanina','sultana']),('sultanina','Sultanina','sultanina','green',['thompson seedless']),
       ('syrah','Syrah','syrah','black',['shiraz']),('shiraz','Shiraz','syrah','black',['syrah'])]
SITES=['before cultivar or generic grape span','last token of cultivar or generic grape span','end of main question or description','true last input token']
SOURCES={'thompson_names':'https://fps.ucdavis.edu/FGRfamilies.cfm?varietyid=1516','typical_market':'https://ipm.missouri.edu/meg/2019/7/tableGrapes/index.cfm',
 'colour_range':'https://www2.gov.bc.ca/assets/gov/farming-natural-resources-and-industry/agriculture-and-seafood/animal-and-crops/crop-production/oa_bc_table_grapes_final.pdf',
 'syrah_names_and_black':'https://fps.ucdavis.edu/FGRfamilies.cfm?varietyid=1487','shiraz_black':'https://fps.ucdavis.edu/FGRfamilies.cfm?varietyid=1400'}
RULE=dict(scope='Discovery in one new crop and two real cultivars. Thompson Seedless/Sultanina and Syrah/Shiraz. No options, examples, colour names, photos, target facts, wine/raisin colour or paired names in the input; each case fresh. No interventions or independent holdout claim.',
   scores='Greedy Qwen BF16, full vocabulary, 16 new tokens including EOS. Require an exact lowercase single basic colour for primary skin. Crop recognizes grape, grapes, grapevine, grape vine; normalize case, surrounding spaces and a final period. Alternate names accept only frozen reciprocal answers from the same cultivar, bare or with grape/grapes suffix. For Thompson Seedless also accept Sultana; record whether exact tested counterpart was recalled. Keep all prose, other true name candidates, failure, wrong organ and truncation.',
   physical='Freeze typical external fresh ripe commercial berry skin: Thompson Seedless green (UC Missouri, typical market green, may turn green-amber); Syrah black (UC Davis FPS berry colour). Grape registry may classify Thompson as white; white is a registry class, not the primary fresh market appearance. Report yellow/amber and black/purple/blue near-descriptors separately without rescuing strict scores. Wine colour and dried skin are other endpoints.',
   gate='Per cultivar: both names separately give grape without the crop cue, both return their prespecified alternate name without choices, and both names in both frames give the strict reference colour at EOS. In each frame the empirical generic grape control must also terminate with a single basic hue and differ from the reference. Empty name must yield unknown for alternate-name task. Only those cultivars pass. Separately show skin wins, recognized correct names, shades and format. If generic colour coincides a trial cannot distinguish specific retrieval. One crop cannot meet earlier 24-pair causal gate.',
   scope_compare='Same question, ripeness, organ and format within a frame. Replace the entire named grape expression with the generic grape noun in controls. Varying designation length and associations can affect activations. Do not claim word-level causality or stored weights.')

def history(token):
    checked_dir(OUT,4*2**30,operation='葡萄真名无资料测试查重')
    c=Client(token_file=token);hits=[]
    for k,v in [('method',METHOD),('q','葡萄'),('q','Sultanina'),('q','Thompson Seedless'),('q','Syrah'),('q','Shiraz'),('q','品种异名'),('q','鲜果外皮')]:
        r=c.request('/runs?'+urlencode({k:v,'limit':30}));hits.append(dict(term=v,total=r['total'],hits=[[z['id'],z['plan']['title']] for z in r['items']]))
    close=read(LAST/'closeout.json');rc=c.request('/runs/'+close['run']+'/receipt?verify=true')
    assert rc['readback_verified'] and rc['receipt_sha256']==close['receipt']
    save(OUT/'history.json',dict(queries=hits,previous=close['run'],previous_receipt=close['receipt'],why=WHY))
    print([(r['term'],r['total']) for r in hits])

def freeze():
    import re
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结葡萄真名与鲜果外皮原题')
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0 and all(not r['total'] for r in h['queries'][1:6])
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);qs=[]
    def add(cid,name,cultivar,role,frame,prompt,span,answers):
        assert not re.search(r'\b(?:'+'|'.join(COLORS+['grey','amber'])+r')\b',prompt,re.I)
        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        e=tok(chat,add_special_tokens=False,return_offsets_mapping=True);offset=chat.index(prompt)
        def ix(text):
            a=offset+prompt.index(text);return [i for i,(l,r) in enumerate(e.offset_mapping) if r>a and l<a+len(text)]
        nn=ix(span);sites=[nn[0]-1,nn[-1],ix('?')[-1],len(e.input_ids)-1]
        assert sites==sorted(sites) and len(e.input_ids)+16<=128
        qs.append(dict(case_id=cid,name=name or ('（留空）' if role=='alias' else 'grape'),family_id=cultivar or 'control',task=role,frame=frame,
                 target=answers[0] if answers else None,accepted=answers,sites=sites,prompt=prompt,actual_input=chat,input_ids=e.input_ids))
    for key,name,cv,hue,ali in [*NAMES,('generic','',None,None,[])]:
        entity=(name+' grape') if name else 'grape'
        for f,prompt in enumerate([f'A grower examines the outside of a fresh, intact {entity} berry at normal harvest maturity. In ordinary daylight, what basic color is the skin typically seen to be?',
            f'Consider a fresh {entity} berry picked at its normal ripe stage. Looking only at the uncut exterior in neutral daylight, which single basic color would an observer usually report?']):
            prompt+=' Give exactly one lowercase English basic color word, with no punctuation or explanation.'
            add(f'{key}/skin/{f}',name,cv,'skin',f,prompt,name or 'grape',[hue] if hue else [])
        if name:
            add(key+'/crop',name,cv,'crop',0,f"A cultivated variety is named '{name}'. Which crop is this a variety of? Give one common English crop name only, or unknown.",name,['grape','grapes','grapevine','grape vine'])
    for key,name,cv,hue,ali in [*NAMES,('blank','',None,None,['unknown'])]:
        extra=' in the United States' if key=='sultanina' else ''
        prompt=f"A grape cultivar is registered under the name '{name}'. What other widely used name identifies this same cultivar{extra}? Return one alternative name only. If the entry is missing or unknown, answer unknown."
        add(key+'/alias',name,cv,'alias',0,prompt,name or "''",ali)
    assert len(qs)==len({tuple(q['input_ids']) for q in qs})==19
    write_lines(OUT/'questions.jsonl',qs);save(OUT/'sources.json',SOURCES)
    for q in qs:
        if q['task']=='alias' and q['name']!='（留空）':
            assert all(ans.lower() not in q['prompt'].lower().replace(q['name'].lower(),'') for ans in q['accepted'])
    sha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY);p=read(ROOT/read((OUT.parent/'unaided_pear_alias_v1')/'closeout.json')['work']/'protocol.json')
    deps={n:file_sha(ROOT/n) for n in ['tests/gpt5/unaided_grape_score.py','tests/gpt5/unaided_crop_native.py','tests/gpt5/unaided_colour_run.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py']}
    plan=p|dict(title='同一葡萄品种的两种真名能否唤起超过类别默认的鲜果表皮颜色',objective=WHY,principle=RULE['scope_compare'],criteria=RULE['gate'],
        hypothesis='真实异名能互相识别的品种，其两个名称在不同问法中都能让鲜果外皮答色胜过物类默认。',alternatives=RULE['physical'],entrypoint_sha256=code,
        dataset=p['dataset']|dict(id=METHOD,content_sha256=sha,questions_file_sha256=sha,revision=sha,case_count=len(qs),split_manifest_sha256=digest(NAMES),exposure=RULE['scope']),
        acquisition=p['acquisition']|dict(seed=3212,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),entrypoint_sha256=code,questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs]),generation=p['acquisition']['generation']|dict(max_new_tokens=16,width=128),capture=p['acquisition']['capture']|dict(readouts=SITES)),
        analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest(RULE),selection=dict(deps=deps,rules=RULE,sources=file_sha(OUT/'sources.json'),history=file_sha(OUT/'history.json'))))
    validate_plan(plan);save(OUT/'protocol.json',plan);print('frozen 19 original prompts',digest(plan))

def execute():
    import unaided_crop_native as collector
    from unaided_grape_score import score
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in [rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',OUT/'registration.json',OUT/'history.json',OUT/'sources.json']:shutil.copyfile(src,w/src.name)
    p=read(w/'protocol.json');sel=p['analysis']['selection']
    assert digest(p)==read(w/'preflight.json')['plan_sha256'] and read(rc/'review.json')['server_run_id']==read(w/'registration.json')['id']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256']
    for n,h in sel['deps'].items():assert file_sha(ROOT/n)==h
    for key in ('sources','history'):assert file_sha(w/(key+'.json'))==sel[key]
    with patch.object(collector,'PARTS',SITES):collector.collect(w,p)
    score(w)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    else:{'freeze':freeze,'run':execute}[sys.argv[1]]()
