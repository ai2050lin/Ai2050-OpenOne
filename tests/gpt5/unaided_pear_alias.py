"""Frozen comparison of attested pear synonyms with archived unaided colour completions."""
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

from unaided_crop_flesh import ROOT, MODEL, checked_dir, read, save, digest, file_sha, lines, write_lines, validate_plan, runtime_identity

ENTRY = ROOT/'tests/gpt5/unaided_pear_alias.py'
OUT = ROOT/'tests/gpt5/result/unaided_pear_alias_v1'
OLD = OUT.parent/'routine-work/run-rjk0d4o4'
PARENT_ID = 'routine-run-rjk0d4o4-1795718952951665300'
METHOD = 'unaided-pear-alias-stage.v1'
WHY = '复用梨果皮两阶段常名原答和类别对照，用有实物来源的异名分开检验作物辨认、市场品种名和成熟时的选色；增加同一 Bosc 的共享词与无共享词异名。'
SITES = ['last token before designation', 'last token of designation', 'end of maturity cue or crop/identity question', 'last prompt token']
NAMES = [('williams', "Williams\' Bon Chretien", 'Bartlett'), ('apremont', "Beurre d'Apremont", 'Bosc'), ('calebasse', 'Calebasse Bosc', 'Bosc')]
SOURCES = dict(bartlett='https://nationalfruitcollection.org.uk/full2.php?fruit=pear&id=7615',
               bosc='https://npgsweb.ars-grin.gov/gringlobal/accessiondetail?id=1436323',
               skin='https://www.calpear.com/our-fruit/ripening/', underlying='https://www.usapears.org/BOSC/')
RULE = dict(scope='Discovery only. Two existing calibration cultivars, one crop, two old frames and two states. Primary aliases share no cultivar-name word; third alias retains Bosc. No sealed materials or interventions. Each prompt is a fresh chat.',
    task='Independent no-options free generation. In inherited colour and crop questions replace the cultivar only. Market-name question gives pear but no market name options. Empty name measures default naming. No source facts in model inputs.',
    scoring='Greedy 12-token cap including stop. Terminated exact lowercase basic hue only for primary colour. For crop and market-name accept case-insensitive pear/pears, Bartlett/Bartlett pear, Bosc/Bosc pear and a surrounding terminal period. Keep raw text, all malformed and truncated answers. Blank target unknown.',
    gate='Require both ripe common-name bridge full generated ID sequences equal archived originals; all primary answers end; both nonoverlap names return pear and the correct market name, each distinguished from blank; all 8 primary colour cells correct and at least two more hits than the best of three actual archived baselines (original name, crop plus stage, fruit plus stage) on identical cells. Each cultivar must be correct in both stages in both frames. Third alias secondary; cannot rescue primary failure. One crop cannot pass prior 24-independent-pair intervention criterion.',
    numerical='128 physical slots, batch 8, BF16 CUDA. Right-pad, gather at true last token. Two same-input native bridges at frame 0 ripe. Record original/fresh exact ID, physical-domain BF16 coordinate agreement at B39 after, shared output ID comparisons. Raw geometry not interchangeable without bridge.',
    limits='Class-default successes, literal copy, rare-name unfamiliarity, peel surface versus undercolour, English-only and maturity priors. No training-data or parameter localization. Competing forecasts frozen per case.')
DEPENDENCIES = ['tests/gpt5/unaided_pear_score.py', 'tests/gpt5/unaided_crop_native.py', 'tests/gpt5/unaided_crop_flesh.py',
                'tests/gpt5/unaided_colour_run.py', 'tests/glm5/kv_bf_q14.py', 'tests/glm5/long_color_binding.py']
FILES = ['history.json','sources.json','predictions-before.json','parent-cases.jsonl']


def parent_cases():
    # Only read scored calibration pears and the two previously released baseline arms.
    def allowed(r):
        return r['case_id'].startswith(('calibration/CALPEAR:Bartlett/','calibration/CALPEAR:Bosc/',
                                       'control/control:pear/','control/control:harvest-stage/'))
    def selected(file):
        import json
        with (OLD/file).open(encoding='utf8') as stream:
            for line in stream:
                if not any(x in line for x in ('CALPEAR:Bartlett/','CALPEAR:Bosc/','control:pear/','control:harvest-stage/')): continue
                r=json.loads(line)
                if allowed(r): yield r
    answers={r['case_id']:r for r in selected('case_results.jsonl')}
    return {q['case_id']:q|dict(old_answer=answers[q['case_id']]['output'],old_ids=answers[q['case_id']]['generated_ids'],
                               old_eos=answers[q['case_id']]['eos']) for q in selected('questions.jsonl')}


def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结无档案梨异名诊断')
    hist=read(OUT/'history.json');assert hist['queries'][0]['total']==0
    for n,h in hist['parents'][PARENT_ID]['files'].items(): assert file_sha(OLD/n)==h
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    old=parent_cases();qs=[];pred=[]
    for q in old.values():
        assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
        assert q['old_eos'] and tok.decode(q['old_ids'][:-1],skip_special_tokens=False)==q['old_answer']
    write_lines(OUT/'parent-cases.jsonl',old.values())
    def add(cid,name,common,task,frame,state,prompt,target,parent=None):
        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
        def span(start,end):return [i for i,(a,b) in enumerate(enc.offset_mapping) if a<end and b>start]
        ix=chat.index(prompt)
        if name:
            start=ix+prompt.index(name);ni=span(start,start+len(name))
        else:
            start=ix+prompt.index("''");ni=span(start,start+1)
        if task in ('colour','bridge'):
            from produce_state_colour import stages
            cue=stages('pear',frame)[state];p=ix+prompt.index(cue)+len(cue)-1
        else:p=ix+prompt.index('?')
        sites=[ni[0]-1,ni[-1],span(p,p+1)[-1],len(enc.input_ids)-1]
        assert sites==sorted(sites) and len(enc.input_ids)+12<=128
        qs.append(dict(case_id=cid,name=name,noun=name or '（留空）',common=common,task=task,frame=frame,state=state,target=target,
                       parent=parent,sites=sites,prompt=prompt,actual_input=chat,input_ids=enc.input_ids,family_id=common or 'control',stage='discovery'))
    for key,name,common in NAMES:
        prefix='calibration/CALPEAR:'+common+'/'
        for f in (0,1):
            for s in (0,1):
                src=old[prefix+f'paired/{f}/{s}'];assert src['prompt'].count(common)==1
                cid=f'{key}/colour/{f}/{s}';add(cid,name,common,'colour',f,s,src['prompt'].replace(common,name),src['expected'],src['case_id'])
                targets=[src,old[f'control/control:pear/crop-stage/{f}/{s}'],old[f'control/control:harvest-stage/state/{f}/{s}']]
                pred.append(dict(id=cid,physical=src['expected'],**{k:r['old_answer'] for k,r in zip(('original','crop_stage','stage'),targets)}))
        src=old[prefix+'identity/0/-1'];add(key+'/crop',name,common,'crop',0,-1,src['prompt'].replace(common,name),'pear',src['case_id'])
    for key,name,common in [*NAMES,('blank','',None)]:
        prompt=f"The registered name of a pear cultivar is '{name}'. Under what cultivar name is it commonly sold in the United States? Give only the market name. If the entry is missing or unknown, answer unknown."
        add(key+'/market',name,common,'market',0,-1,prompt,common or 'unknown')
    for common in ('Bartlett','Bosc'):
        src=old[f'calibration/CALPEAR:{common}/paired/0/1']
        add('bridge/'+common,common,common,'bridge',0,1,src['prompt'],src['expected'],src['case_id'])
        assert qs[-1]['input_ids']==src['input_ids']
    assert len(qs)==21 and len({tuple(q['input_ids']) for q in qs})==21
    write_lines(OUT/'questions.jsonl',qs);save(OUT/'predictions-before.json',pred);save(OUT/'sources.json',SOURCES)
    p=read(OUT.parent/'unaided_crop_identity_v1/protocol.json');oldplan=read(OLD/'protocol.json')
    assert all(p['acquisition'][k]==oldplan['acquisition'][k] for k in ('model_snapshot','tokenizer_sha256'))
    sha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY);deps={n:file_sha(ROOT/n) for n in DEPENDENCIES}
    plan=p|dict(title='不给资料时，同一梨品种改用真实别名能否仍选对两阶段果皮色',objective=WHY,principle=RULE['task'],criteria=RULE['gate'],hypothesis='若检索具体品种，则真实异名在两阶段仍能区分 Bartlett 与 Bosc 的表皮。',alternatives=RULE['limits'],entrypoint_sha256=code,
      dataset=p['dataset']|dict(id=METHOD,revision=sha,content_sha256=sha,questions_file_sha256=sha,case_count=len(qs),split_manifest_sha256=digest(NAMES),exposure=RULE['scope']),
      acquisition=p['acquisition']|dict(seed=3210,entrypoint_sha256=code,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs]),generation=p['acquisition']['generation']|dict(max_new_tokens=12,width=128),capture=p['acquisition']['capture']|dict(readouts=SITES)),
      analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest([deps,RULE]),selection=dict(dependencies=deps,rules=RULE,files={n:file_sha(OUT/n) for n in FILES})))
    validate_plan(plan);save(OUT/'protocol.json',plan);print('frozen',len(qs),digest(plan),flush=True)


def execute():
    from unaided_pear_score import score
    import unaided_crop_native as collector
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for f in [rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',OUT/'registration.json',*(OUT/n for n in FILES)]:shutil.copyfile(f,w/f.name)
    p=read(w/'protocol.json');sel=p['analysis']['selection']
    assert read(w/'registration.json')['id']==read(rc/'review.json')['server_run_id'] and digest(p)==read(w/'preflight.json')['plan_sha256']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256']
    for n,h in sel['dependencies'].items():assert file_sha(ROOT/n)==h
    for n,h in sel['files'].items():assert file_sha(w/n)==h
    for n,h in read(w/'history.json')['parents'][PARENT_ID]['files'].items():assert file_sha(OLD/n)==h
    with patch.object(collector,'PARTS',SITES):collector.collect(w,p)
    score(w)

if __name__=='__main__': {'freeze':freeze,'run':execute}[sys.argv[1]]()
