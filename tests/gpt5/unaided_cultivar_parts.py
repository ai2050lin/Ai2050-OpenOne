"""A no-context, original-model pilot crossing edible fruit identity and requested part."""
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

from unaided_bilingual_colour import ROOT, MODEL, COLORS, checked_dir, read, save, digest, file_sha, lines, write_lines, validate_plan, runtime_identity
from unaided_consistency_norms import OUT as PARENT, TEST

ENTRY=ROOT/'tests/gpt5/unaided_cultivar_parts.py'
OUT=PARENT.parent/'unaided_cultivar_parts_v1'
METHOD='unaided-cultivar-fruit-part-native.v1'
WHY='在相同成熟条件与问法下，区分举出品种、只给物种、只给果实对所问部位颜色的作用；复用旧通用猕猴桃原答，新增同色草莓对照。'
NAMES={'hayward':('Hayward kiwifruit','kiwi',('brown','green')),
       'hort':('Hort16A kiwifruit','kiwi',('brown','yellow')),
       'albion':('Albion strawberry','strawberry',('red','red')),
       'kiwi':('kiwifruit','kiwi',()),'berry':('strawberry','strawberry',()),'fruit':('fruit','none',())}
PARTS=('skin','outer flesh','whole')
POSITIONS=['last word of fruit name','last token specifying part or whole fruit','question mark','last prompt token']
RULE=dict(scope='Discovery only. Two related kiwifruit cultivars count as one crop family; Albion is one independent crop. Two fixed English wordings, no demonstrations or reference document. Seed words and colour-bearing brands excluded. Strict single basic hue in a naturally ended answer; keep separate exact-subtype and partial/alternative/uncertain evidence without changing gates. No success-based selection, no interventions or generalization claims.',
    controls='Each of two frames crosses all six subjects with skin, outer flesh, or an unspecific whole-fruit question. Reuse four previous generic kiwi outputs separately. Never assign a cultivar-specific gold label to generic fruit or whole-fruit prompts. For each part, compare strict named prediction with the same wording and part in the unnamed fruit control and respective species-only control. Actual cultivar-name strings differ in token length; no within-position attribution to name tokens.',
    score='Frozen canonical strict terms brown/green, brown/yellow, red/red for skin/flesh of Hayward/Hort16A/Albion. Remove case, wrapping quotes, markdown emphasis and one trailing period as parent. Ground truth for Hayward skin explicitly greenish brown; strict brown denotes coarse basic hue. Separately record prelisted accepted shades, compound colour, narrative, abstention and truncated text. First-step score is max unnormalized logit over registered spelling variants per basic colour; margin target minus strongest remaining basic colour. This is not the probability of generating a whole answer. Report per frame D=(sGreen-sYellow)[Hayward flesh]-(sGreen-sYellow)[Hort16A flesh].',
    thresholds='Both frames separately: at least 90% EOS and 85% strict English basic format on all 6 named scored cells; all four kiwi cells correct including same skin and different flesh; both Albion parts red; at least .25 absolute advantage across the six named scored cells against repeated species-only output and separately against unnamed fruit outputs; and D>=1 logit in each frame. Frames and repeated parts do not create independent families; no hypothesis test or intervention even if pilot passes. Annotate all failed component gates.',
    physical='Reference for Albion measures internal fruit tissue generally, without a specified depth. Fruit skin means the external fruit surface, separate from seeds and calyx. All physical reference hues are scoped to eating-ripe fruit and are not all-observer choice frequencies.')


def prompt(name,part,frame):
    if not frame:
        text=f'Consider a ripe {name}. What color is '
        return (text+'it usually? Give a color term.','it usually') if part=='whole' else (text+f'its {part}? Give a color term.',part)
    focus='whole fruit' if part=='whole' else part
    return (f'At a produce stand, someone picks up a ripe {name}. The fruit is ready to eat and is viewed in ordinary daylight. '
        f'Looking only at the {focus}, which color would you normally report? Reply with just the color term.',focus)


def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结水果品种与部位行为试跑')
    history=read(OUT/'history.json');assert history['queries'][0]['total']==0 and 'nearby' in history
    sources=read(OUT/'sources.json');tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    original={r['prompt'] for r in sources['kiwi']['facts']}
    rows=[]
    for key,(name,family,targets) in NAMES.items():
        for f in (0,1):
            for i,part in enumerate(PARTS):
                text,focus=prompt(name,part,f)
                assert not any(c in text.lower().replace('strawberry','').split() for c in COLORS)
                chat=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
                start=chat.index(name,chat.index(text))
                def span(n,after):
                    a=chat.index(n,after);b=a+len(n)
                    return [j for j,(s,t) in enumerate(enc.offset_mapping) if s<b and t>a]
                noun=span(name,start);pos=span(focus,start+len(name));question=span('?',start+len(name))
                sites=[noun[-1],pos[-1],question[-1],len(enc.input_ids)-1]
                assert sites==sorted(sites)
                rows.append(dict(id=key,case_id=f'{key}/{f}/{i}',noun=name,family_id=family,frame=f,part=part,stage='discovery',category=family,
                    expected=targets[i] if targets and i<2 else None,prompt=text,actual_input=chat,input_ids=enc.input_ids,span=noun,sites=sites))
    assert len(rows)==36 and len(original)==4 and original<={q['prompt'] for q in rows}
    assert len(set(q['prompt'] for q in rows))==36
    write_lines(OUT/'questions.jsonl',rows)
    sha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY)
    prior=read(TEST/'protocol.json')
    deps={n:file_sha(ENTRY.with_name(n)) for n in ('unaided_cultivar_score.py','unaided_bilingual_score.py','unaided_colour_run.py','real_object_color_atlas.py','unaided_colour_memory.py')}
    deps['tests/glm5/kv_bf_q14.py']=file_sha(ROOT/'tests/glm5/kv_bf_q14.py')
    phase=prior|dict(title='无档案条件下果实品种与所问部位如何改变选色',objective=WHY,principle=RULE['controls'],hypothesis='问果肉时给出所测猕猴桃品种能改变自由选词；问果皮时保持同一基本色。独立草莓对照两处均保持红。',
        alternatives=RULE['physical'],criteria=RULE['thresholds'],execution_args=['run'],entrypoint_sha256=code,
        dataset=prior['dataset']|dict(id=METHOD,revision=sha,content_sha256=sha,questions_file_sha256=sha,case_count=len(rows),split_manifest_sha256=digest(NAMES),exposure=RULE['scope']),
        acquisition=prior['acquisition']|dict(seed=3206,entrypoint_sha256=code,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),
            questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in rows]),capture=prior['acquisition']['capture']|dict(readouts=POSITIONS),
            generation=prior['acquisition']['generation']|dict(max_new_tokens=32,width=((max(len(q['input_ids']) for q in rows)+47)//16)*16)),
        analysis=prior['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest([RULE,deps['unaided_cultivar_score.py']]),
            selection=dict(rules=RULE,dependencies=deps,choices=prior['analysis']['selection']['choices'],history=file_sha(OUT/'history.json'),source=file_sha(OUT/'sources.json'))))
    validate_plan(phase);save(OUT/'protocol.json',phase)
    print('Frozen',len(rows),'no-document inputs; exact reuse of four prepared prompts.',flush=True)


def execute():
    import unaided_colour_run as runner
    from unaided_cultivar_score import score
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True)
    rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for p in (rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',OUT/'history.json',OUT/'registration.json',OUT/'sources.json'):
        shutil.copyfile(p,w/p.name)
    assert read(w/'registration.json')['id']==read(rc/'review.json')['server_run_id']
    with patch.object(runner,'D',w),patch.object(runner,'ENTRY',ENTRY):
        runner.collect()
    os.lseek(1,0,os.SEEK_END)
    meta=read(w/'native.json');meta['positions']=POSITIONS;save(w/'native.json',meta)
    score(w)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()
