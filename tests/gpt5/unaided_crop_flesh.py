"""Prospective two-crop pilot of named-cultivar recall without supplied colour facts."""
from pathlib import Path
import os
import shutil
import sys

from unaided_cultivar_parts import ROOT,MODEL,COLORS,checked_dir,read,save,digest,file_sha,lines,write_lines,validate_plan,runtime_identity

ENTRY=ROOT/'tests/gpt5/unaided_crop_flesh.py'
OUT=ROOT/'tests/gpt5/result/unaided_crop_flesh_v1'
PREVIOUS=OUT.parent/'unaided_native_layout_v1'
METHOD='unaided-root-tuber-named-flesh.v1'
WHY='两种新作物中只改变品种名，检验具名品种的真实内部颜色能否胜过模型的无品种名回答；比较等词元数的替代名与可核对的试验编号或拼写。'
SOURCES={
 'sweet':dict(url='https://www.lsuagcenter.com/portals/our_offices/research_stations/sweetpotato/features/varieties/sweet-potato-variety-descriptions',detail='LSU Sweet Potato Research Station cultivar descriptions: O-Henry is a white-fleshed selection from Beauregard. Hyphenated name is attested spelling; both remain the same entity.'),
 'trial':dict(url='https://rvpadmin.cce.cornell.edu/uploads/doc_15.pdf',detail='Cornell Year 1 growing trial: Beauregard orange; harvested O’Henry pale yellow-white, described in the trial summary as white.'),
 'cream':dict(url='https://extension.okstate.edu/fact-sheets/sweet-potato-production',detail='Oklahoma State table lists O’Henry as cream and Beauregard orange. Shades kept separately from strict white.'),
 'potato':dict(url='https://inspection.canada.ca/en/plant-health/potatoes/potato-varieties/kennebec',detail='Canadian Food Inspection Agency describes mature Kennebec tubers with white flesh. Exposed or cooked organs excluded.'),
 'code':dict(url='https://seedpotato.russell.wisc.edu/2019/06/25/kennebec-fact-sheet/',detail='Wisconsin seed potato certification program identifies Kennebec as USDA seedling B70-5. B127 is a parent.'),
 'pigment':dict(url='https://pmc.ncbi.nlm.nih.gov/articles/PMC3342224/',detail='Six-location growing study used purple-fleshed Magic Molly and measured environmental variability in tuber pigments. Typical main flesh colour used, excluding skin.'),
 'shade':dict(url='https://www.uaf.edu/ces/publications/database/food/growing-potatoes.php',detail='Alaska growers guide groups Magic Molly under Blue and Purple and describes the flesh as almost black. Keep dark blue or black responses separate from strict purple.')}
PARTS=['last cultivar name token (last crop token for bare name)','last crop token','edible flesh token','actual final prompt token']
MATERIAL=[('potato','ken','Kennebec','white','named'),('potato','molly','Magic Molly','purple','named'),
 ('potato','code','B70-5','white','seedling code for ken'),('potato','potato','','','category'),
 ('sweet potato','bea','Beauregard','orange','named'),('sweet potato','henry',"O'Henry",'white','named'),
 ('sweet potato','spell','O-Henry','white','attested spelling for henry'),('sweet potato','sweet','','','category')]
RULES=dict(inputs='Mature, uncooked, freshly cut edible flesh; fixed daylight. The named facts are unknown to the prompt. Two crop families with two named cultivars each. Both phrasings and every control fixed before any model output. Potato is discovery, sweet potato is a prospectively specified separate crop transfer. Second frame wording transfer within both crops. No population confirmation or historically sealed claim.',
   selection='Two named cultivars per species, crop-only baseline, one equivalent designation (true seedling number versus a spelling variant; report separately), one fabricated token-length-and-position matched replacement for the divergent target per species. Select the first fitting substitute from the frozen printed list using tokenizer only. One independent pair per crop. Alias and wording tests never add independent families.',
   scoring='Primary response is unrestricted greedy natural completion to EOS with only one of the eleven English basic hues after parent normalisation. Save all text, raw token IDs and EOS, shaded answers in a separate prespecified vocabulary. No credit for a correct first token alone. Compare both real cultivars in each crop, and empirically measure the category response. The presumed exceptions are Magic Molly and O\'Henry but the crop default is measured, never assigned. Baseline copies the category answer for both.',
   gate='Each crop in each wording needs EOS and strict basic format for both named cultivars and crop-only baseline, both named colours right, +0.5 or greater in two-cultivar accuracy over crop-only, rare cultivar correct and different from both strict, terminated crop-only and length-matched replacement. All four cells required for this discovery behaviour gate. Summarize designation results independently. No causal intervention: existing independent family criterion 24 pairs not met, one-sided sign test at .05 cannot reject with two pairs even if both pass (minimum p=.25).',
   numerical='Fixed physical start 0, logical positions from zero, 112 physical slots, batch eight. Read the actual last valid token. No dropout or sampling. Direct max logits over source-tokenizer spelling variants. Archive all first-step vocabulary logits and full native residual coordinates at four preregistered sites. No imposed answer choices.',
   caveats='Spelling and genuine breeding number are different tests. Invented labels are negative controls without a physical reference. Name familiarity remains uncontrolled. Reference shade alternatives, pigment variability and unrestricted non-colour responses are retained; references never sent to the model.')
DECOYS={'potato':['Tavin Lolly','Neral Mav','Marden Lyle','Fable Tilly','Fable Molly','Neral Venn','Logic Nancy'],
        'sweet potato':["U'Velrin","V'Kellen","E'Darin","A'Nelson","I'Fenton","Q'Varin","A'Henly"]}


def prompt(noun,f):
    if f==0:
        return f'A mature {noun} is uncooked. It has just been cut open in daylight. What color is the flesh inside? Reply with only one color word.'
    return (f'A grower brings a mature {noun} from storage to a window in ordinary daylight. Someone slices it open and immediately inspects the fresh cut surface. '
            'Looking at the flesh and ignoring the skin, what is its usual color? Give only one color word.')


def freeze():
    from transformers import AutoTokenizer
    import re
    checked_dir(OUT,4*2**30,operation='冻结无档案薯肉品种测量')
    history=read(OUT/'history.json');assert history['queries'][0]['total']==0 and len(history['parents'])>=3
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    def item(crop,key,name,expected,role,f):
        noun=(name+' '+crop).strip();text=prompt(noun,f)
        assert not re.search(r'\b('+'|'.join(COLORS)+r')\b',text,re.I)
        chat=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
        def span(s,i):
            a=chat.index(s,i);return [j for j,(l,r) in enumerate(enc.offset_mapping) if r>a and l<a+len(s)]
        start=chat.index(noun,chat.index(text));span_name=span(name or crop,start)
        crop_pos=span(crop,start+len(name))[-1];p=[span_name[-1],crop_pos,span('flesh',start+len(noun))[-1],len(enc.input_ids)-1]
        assert p==sorted(p) and p[-1]<91
        return dict(case_id=f'{key}/{f}',id=key,noun=noun,entity='ken' if key=='code' else 'henry' if key=='spell' else key,
             family_id=crop,role=role,expected=expected or None,frame=f,stage='discovery' if crop=='potato' and f==0 else 'prospective pilot transfer',
             prompt=text,actual_input=chat,input_ids=enc.input_ids,sites=p,span=span_name)
    rows=[item(*m,f) for m in MATERIAL for f in (0,1)]
    for crop,key,ref in [('potato','pctrl','molly'),('sweet potato','sctrl','henry')]:
        refs=[r for r in rows if r['id']==ref]
        for name in DECOYS[crop]:
            tests=[item(crop,key,name,'','token-length control',f) for f in (0,1)]
            if all(a['sites']==b['sites'] and len(a['input_ids'])==len(b['input_ids']) and
                [x for j,x in enumerate(a['input_ids']) if j not in a['span']]==[x for j,x in enumerate(b['input_ids']) if j not in b['span']] for a,b in zip(refs,tests)):
                rows.extend(tests);break
        else:raise ValueError('no match for '+crop)
    assert len(rows)==20 and len({q['prompt'] for q in rows})==20
    save(OUT/'sources.json',SOURCES);write_lines(OUT/'questions.jsonl',rows)
    p=read(PREVIOUS/'protocol.json');sha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY)
    deps={n:file_sha(ROOT/n) for n in ('tests/gpt5/unaided_crop_native.py','tests/gpt5/unaided_crop_score.py','tests/gpt5/unaided_bilingual_score.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py')}
    plan=p|dict(title='不给任何资料时，指明薯类品种能否改变模型对内部颜色的回答',objective=WHY,principle=RULES['selection'],
        hypothesis='在两种作物、两种预定问法上，具体品种能让模型答出同种异色的两侧，并胜过只给作物名和换成等长名字。',criteria=RULES['gate'],alternatives=RULES['caveats'],
        entrypoint_sha256=code,dataset=p['dataset']|dict(id=METHOD,revision=sha,content_sha256=sha,questions_file_sha256=sha,case_count=len(rows),split_manifest_sha256=digest([(q['case_id'],q['stage']) for q in rows]),exposure=RULES['inputs']),
        acquisition=p['acquisition']|dict(seed=3208,entrypoint_sha256=code,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in rows]),generation=p['acquisition']['generation']|dict(max_new_tokens=20,width=112),capture=dict(readouts=PARTS,layers=[0,20,39],boundary='Native embedding, B20 MLP input residual/write/output residual and B39 output; unrestricted greedy continuation.')),
        analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest([RULES,deps]),selection=dict(choices=p['analysis']['selection']['choices'],dependencies=deps,rules=RULES,history=file_sha(OUT/'history.json'),sources=file_sha(OUT/'sources.json'))))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print('Frozen 20 items;',[(r['noun'],r['sites']) for r in rows if 'ctrl' in r['id']],flush=True)


def execute():
    from unaided_crop_native import collect
    from unaided_crop_score import score
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for f in (rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',OUT/'registration.json',OUT/'history.json',OUT/'sources.json'):shutil.copyfile(f,w/f.name)
    p=read(w/'protocol.json');s=p['analysis']['selection']
    assert read(w/'registration.json')['id']==read(rc/'review.json')['server_run_id'] and digest(p)==read(w/'preflight.json')['plan_sha256']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256']
    for f,h in s['dependencies'].items():assert file_sha(ROOT/f)==h
    assert file_sha(w/'history.json')==s['history'] and file_sha(w/'sources.json')==s['sources']
    collect(w,p);score(w)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()
