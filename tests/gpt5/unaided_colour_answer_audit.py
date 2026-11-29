"""Register and rescore an archived discovery run with separate semantic, surface and EOS fields."""
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
import shutil
import sys

from unaided_request_pilot import OUT as PILOT, ROOT, Client, checked_dir, digest, file_sha, lines, read, save, validate_plan, write_lines

PARENT=Path(read(PILOT/'work.json')['work'])
OUT=PILOT.parent/'unaided_colour_answer_audit_v1'
ENTRY=ROOT/'tests/gpt5/unaided_colour_answer_audit.py'
PARSER=ENTRY.with_name('unaided_colour_answer_parser.py')
METHOD='archived-unaided-colour-semantic-form-eos.v1'
WHY='复用第 3195 轮全部 80 个生成序列，在不看参照色的条件下识别是否肯定回答了某个基本色，分别检查内容、格式和自然结束。'
RULE=dict(
    exposure='Discovery only. All 20 previously exposed families, both frames and requests from Phase 3195; 8 and 32 are prefixes of the very same generated sequence. Do not open any lockbox. Original scores and gates retained. No new Qwen forward or perturbation.',
    parser='Accept one of eleven basic English colours including grey/gray, with balanced quotation/emphasis, terminal punctuation, or an explicit affirmative predicate of the prompted whole object/its typical colour. Use bounded full-match templates in the hashed implementation. Separately flag part/state restrictions, negation, multiple colours, hedging, unrelated or unsupported phrasing, nonbasic terms, incomplete answers. Never convert light/dark/golden/silver to a basic colour by guesswork. Decode without seeing the human target; compare only after extraction. Shape is a control for returning non-colour text, not a test of actual shape.',
    surface='Retain verbatim answer, exact unadorned word, punctuation-only, balanced markup, single lexical colour word including harmless formatting, sentence or other and EOS. Compute correct/total and recognized/total on all prompts, truncations included. Keep the original and revised call next to each other.',
    review='Annotate all distinct normalized-by-exact-text completed colour-prompt strings plus truncations in shuffled order with EOS; do not show reference, noun field, frame, scores or parser labels. One analyst informed of the previously published examples, some actual texts include the noun. No claim of a blinded independent human panel. Semantic reference is a directly asserted whole-object basic colour or abstention. Report coverage, false credit and missed affirmations on complete responses and all response records per frame/cap. This calibration is not a new model test.',
    gate='On completed 32-step colour responses, at least 95% precision and 90% recall relative to masked reading of definite basic-colour affirmations; zero semantic misattributions and zero credits for truncated answers. If no positives, gate cannot pass. Engineering cases must check negation, conflicting colours, conditions, parts, unknown forms and wrappers in isolation. Report the old thresholds unchanged. Calculate revised descriptive 65% semantic accuracy, 85% lexical single-colour format, 90% EOS, 75% shape non-colour for both frames/caps, never apply post-hoc numbers to promote a discovery run to held-out or causal evidence.')
PARENT_FILES=('protocol.json','questions.jsonl','case_results.jsonl','native-answers.jsonl','native.json','conclusion.json','validation.json','物品原值-3D.html')


def history(token):
    checked_dir(OUT,256*2**20,operation='校准无档案答词的离线测量')
    c=Client(token_file=token)
    queries=[]
    for k,v in [('method',METHOD),('q','评分'),('q','回答预算'),('q','无档案'),('q','基本色')]:
        a=c.request('/runs?'+urlencode({k:v,'limit':24}))
        queries.append(dict(term=v,total=a['total'],matches=[(r['id'],r['plan']['title']) for r in a['items']]))
    receipts={}
    for folder in (PARENT,PILOT.parent/'unaided_name_colour_memory_v1',PILOT.parent/'unaided_colour_shape_request_v1'):
        ack=read(folder/'closeout.json')
        server=c.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert server['readback_verified'] and not server['missing_core_roles'] and server['receipt_sha256']==ack['receipt']
        hashes={v['name']:v['sha256'] for v in server['artifacts']}
        selected=PARENT_FILES if folder==PARENT else ('conclusion.json',)
        inputs={n:file_sha(folder/n) for n in selected}
        assert all(hashes[n]==v for n,v in inputs.items())
        receipts[ack['run']]=dict(receipt=ack['receipt'],files=inputs)
    save(OUT/'history.json',dict(matches=queries,receipts=receipts,parent=read(PARENT/'closeout.json')['run'],why=WHY))
    print([(q['term'],q['total']) for q in queries])


def freeze(token):
    hist=read(OUT/'history.json');assert hist['matches'][0]['total']==0
    plan=read(PARENT/'protocol.json');shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    a=plan['analysis']|dict(method_version=METHOD,code_sha256=digest([file_sha(ENTRY),file_sha(PARSER)]),
        scoring_sha256=digest(RULE),selection=dict(rules=RULE,parser=file_sha(PARSER),history=file_sha(OUT/'history.json')),
        required_artifact_roles=['questions','case_results','results','evidence'])
    p=plan|dict(title='无档案物名答颜色，区分含义、表面格式与截断的离线校准',objective=WHY,principle=RULE['parser'],hypothesis='分开口头回答的意思与形式，可以找回肯定基本色，同时避免给截断或有歧义的回答误记正确。',alternatives=RULE['review'],criteria=RULE['gate'],execution_args=['analyse'],entrypoint_sha256=file_sha(ENTRY),analysis=a)
    validate_plan(p);save(OUT/'protocol.json',p);cl=Client(token_file=token);pf=cl.preflight(p);save(OUT/'preflight.json',pf)
    assert any(r['run_id']==hist['parent'] and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
    assert all('same_analysis_key' not in r['reasons'] for r in pf['matches'])
    reg=cl.start(pf,'unaided-answer-'+digest(p)[:19],'analysis_only',WHY,hist['parent']);save(OUT/'registration.json',reg)
    shutil.copyfile(ENTRY,OUT/'test.py');print('Registered',reg['id'])


def blindset():
    assert read(OUT/'registration.json')['state']=='running'
    prov=read(PARENT/'conclusion.json')['provenance']
    assert file_sha(PARSER)==read(OUT/'protocol.json')['analysis']['selection']['parser']
    cases=lines(PARENT/'case_results.jsonl')
    unique={(d['output'],d['eos']) for c in cases if c['attribute']=='color' for d in c['budget'].values()}
    rows=[dict(key=digest(['3196',raw,ended])[:12],output=raw,ended=ended) for raw,ended in unique]
    rows.sort(key=lambda r:r['key'])
    assert len({r['key'] for r in rows})==len(rows)
    save(OUT/'masked.json',dict(provenance=prov,rows=rows))
    for i,r in enumerate(rows): print(i,r['key'],r['ended'],repr(r['output']))


if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='masked':blindset()
    elif sys.argv[1]=='analyse':
        from unaided_colour_answer_report import analyse
        analyse()
