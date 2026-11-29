"""Discovery-only calibration of two unseen request frames before colour-memory confirmation."""
from collections import Counter
from pathlib import Path
import json
import os
import re
import shutil
import sys
from unittest.mock import patch
from urllib.parse import urlencode

from unaided_colour_memory import MODEL, ROOT, COLORS, Client, checked_dir, digest, file_sha, lines, read, save, validate_plan, write_lines, runtime_identity
from unaided_colour_history import D as SUBJECT
from unaided_attribute_history import D as REQUEST

HERE = Path(__file__).resolve()
OUT = SUBJECT.parent / 'unaided_request_discovery_pilot_v1'
METHOD = 'unaided-fresh-request-discovery-capped-answer.v1'
WHY = '在未参加上轮属性对照的发现家族上检验直接与长句问法及 8/32 步预算，核准完整颜色回答；首次保留属性词处与其后共同标点的原生值。'
RULE = dict(
    panel='Phase 3193 fit families only. Exclude every family that contributed a question to Phase 3194. One name per remaining family, first by fixed digest of [3195,id]. Include every such family; no selection on Qwen outcomes. Names were measured elsewhere. No confirmation, old lockbox or ecological instance claim.',
    frames='Use two unseen English frames. Each has a colour and shape version differing by exactly one token, located after the object. No examples, answer choices, or reference labels. Shape is solely a non-colour request control.',
    measurement='Greedy BF16 original weights, thinking disabled, maximum 32 new tokens including EOS. For the same stream report full scoring at 8 and at 32. Separate literal single basic colour, unambiguous one-basic-colour in a short grammatical response or a frozen grey/gray spelling, conflicting/multiple, incorrect, no recognized colour, missing EOS. Never credit truncated output. Shape success requires natural EOS, a nonempty output and no recognized standalone basic colour; semantic correctness of shape untested.',
    gate='Discovery calibration requires at least 12 disjoint families with >=4 reference colours, at least 90% EOS per frame and request, >=65% correct full colour responses per frame, >=85% single basic-colour format per frame, >=75% shape control per frame. For each frame/arm, select 8 only when it independently passes all applicable thresholds, else 32 if it passes. Only advance if both frames and both arms pass at a common budget. No held-out causal/effect or parameter claim. Retain all four arms, mismatches and exceptions.',
    controls='Frozen diagnostic comparison: for every entity both requests have identical pre-attribute text and same token layout. Capture the last noun token, attribute token, punctuation after the attribute and final prompt token at native B20 and B39 and compare within-frame same-name pre-attribute states. Text contains no colour cue. Centre preflight, source hashes, bitwise residual arithmetic and vocabulary readback required. No activation or weight edits.')


def history(token):
    checked_dir(OUT, 2*2**30, operation='无档案物名回答预算校准')
    client = Client(token_file=token)
    queries = []
    for field, value in [('method', METHOD), ('q', '属性请求'), ('q', '回答容量'), ('q', '截断'), ('q','无档案')]:
        rows = client.request('/runs?' + urlencode({field:value, 'limit':20}))
        queries.append(dict(query=value,total=rows['total'],matches=[(r['id'],r['plan']['title']) for r in rows['items']]))
    parents = {}
    for folder in (SUBJECT, REQUEST):
        old = read(folder/'closeout.json')
        receipt = client.request('/runs/'+old['run']+'/receipt?verify=true')
        assert receipt['readback_verified'] and old['receipt']==receipt['receipt_sha256']
        hashes = {a['name']:a['sha256'] for a in receipt['artifacts']}
        inputs = {n:file_sha(folder/n) for n in ('questions.jsonl','protocol.json','conclusion.json')}
        assert all(v==hashes[n] for n,v in inputs.items())
        parents[folder.name] = dict(run=old['run'],receipt=old['receipt'],inputs=inputs)
    save(OUT/'history.json',dict(queries=queries,parents=parents,new_validation=WHY))
    print([(q['query'],q['total']) for q in queries],flush=True)


FRAMES = [
    ('Object name: ', '. In one word, what is its usual {attr}?'),
    ('Imagine that a reader has come across the following name in a passage about everyday objects: ',
     '. The reader is thinking of an ordinary example as it appears in daylight. Give one English word for its typical {attr}.'),
]
POSITIONS = ['last subject token','attribute request token','punctuation after attribute','last prompt token']
SOURCE = ROOT/'tests/gpt5/unaided_request_pilot.py'


def freeze():
    from transformers import AutoTokenizer
    history_record = read(OUT/'history.json')
    assert history_record['queries'][0]['total']==0
    prior = read(REQUEST/'protocol.json')
    old_families = {r['family_id'] for r in lines(REQUEST/'questions.jsonl')}
    candidates = [r for r in lines(SUBJECT/'questions.jsonl') if r['stage']=='fit' and r['frame']==0 and r['family_id'] not in old_families]
    families = {}
    for r in sorted(candidates,key=lambda r:digest([3195,r['id']])):
        families.setdefault(r['family_id'],r)
    tok = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs = []
    for r in families.values():
        for f,(prefix,suffix) in enumerate(FRAMES):
            arms = []
            for attr in ('color','shape'):
                prompt = prefix+r['noun']+suffix.format(attr=attr)
                chat = tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                enc = tok(chat,add_special_tokens=False,return_offsets_mapping=True)
                start = chat.index(prompt)+len(prefix)
                end = start+len(r['noun'])
                span = [i for i,(a,b) in enumerate(enc.offset_mapping) if a<end and b>start]
                mark = chat.index(attr,end)
                pos = next(i for i,(a,b) in enumerate(enc.offset_mapping) if a<=mark<b)
                assert enc.offset_mapping[pos][1]==mark+len(attr) and chat[slice(*enc.offset_mapping[pos+1])] in '.?'
                arms.append(dict(id=r['id'],case_id=f"{r['id']}/{f}/{attr}",noun=r['noun'],expected=r['expected'],reference=r['reference'],
                    family_id=r['family_id'],category=r['category'],frame=f,attribute=attr,stage='discovery',span=span,
                    input_ids=enc.input_ids,prompt=prompt,actual_input=chat,sites=[span[-1],pos,pos+1,len(enc.input_ids)-1]))
            assert arms[0]['sites']==arms[1]['sites']
            assert [i for i,(x,y) in enumerate(zip(arms[0]['input_ids'],arms[1]['input_ids'],strict=True)) if x!=y]==[arms[0]['sites'][1]]
            qs.extend(arms)
    assert len(families)>=12 and len({r['expected'] for r in qs})>=4
    write_lines(OUT/'questions.jsonl',qs)
    h=file_sha(OUT/'questions.jsonl')
    dependencies={n:file_sha(SOURCE.with_name(n)) for n in ['unaided_colour_run.py','real_object_color_atlas.py','unaided_colour_memory.py','unaided_request_pilot_score.py']}
    dependencies['tests/glm5/kv_bf_q14.py']=file_sha(ROOT/'tests/glm5/kv_bf_q14.py')
    code=file_sha(SOURCE)
    plan=prior|dict(title='无档案物名，两种新问法的完整作答预算和属性词原值校准',objective=WHY,principle=RULE['measurement'],hypothesis='在发现样本中直接和长句提问都能在预定预算内给出可评分的典型颜色。',criteria=RULE['gate'],alternatives=RULE['controls'],
        entrypoint_sha256=code,execution_args=['run'],dataset=prior['dataset']|dict(id=METHOD,content_sha256=h,questions_file_sha256=h,case_count=len(qs),split_manifest_sha256=digest(sorted(families)),exposure=RULE['panel']),
        acquisition=prior['acquisition']|dict(entrypoint_sha256=code,questions_file_sha256=h,inputs_sha256=digest([r['input_ids'] for r in qs]),seed=3195,environment_sha256=digest(runtime_identity()),code_sha256=digest(dependencies),
            generation=prior['acquisition']['generation']|dict(max_new_tokens=32,width=(max(len(r['input_ids']) for r in qs)+47)//16*16),
            capture=prior['acquisition']['capture']|dict(readouts=POSITIONS)),
        analysis=prior['analysis']|dict(method_version=METHOD,code_sha256=digest(dependencies),scoring_sha256=digest(RULE),selection=dict(rules=RULE,history=file_sha(OUT/'history.json'),dependencies=dependencies,choices=prior['analysis']['selection']['choices'])))
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    print('Discovery only:',len(families),'families',len(qs),'questions',dict(Counter(r['expected'] for r in families.values())),flush=True)


def execute():
    from unaided_request_pilot_score import score
    import unaided_colour_run as runner
    work=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True)
    rec=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for path in (rec/'questions.jsonl',rec/'protocol.json',rec/'preflight.json',OUT/'history.json',OUT/'registration.json'):
        shutil.copyfile(path,work/path.name)
    assert read(work/'registration.json')['id']==read(rec/'review.json')['server_run_id']
    with patch.object(runner,'D',work),patch.object(runner,'ENTRY',SOURCE):
        runner.collect()
    # The inherited collector appends line-buffered logs to the routine runner's log file.
    os.lseek(1,0,os.SEEK_END)
    native=read(work/'native.json')
    native['positions']=POSITIONS
    save(work/'native.json',native)
    score(work)


if __name__=='__main__':
    if sys.argv[1]=='history':
        history(sys.argv[2])
    elif sys.argv[1]=='freeze':
        freeze()
    elif sys.argv[1]=='run':
        execute()
