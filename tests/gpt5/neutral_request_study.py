"""Freeze the single-token colour versus open-word prompt and its family endpoints."""
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from transformers import AutoTokenizer
from neutral_request_material import D, TITLE, METHOD, PREVIOUS, TARGET, REQUEST, ROOT, Client, MODEL, save, read, file_sha, lines, checked_dir
from unaided_colour_memory import digest, validate_plan, write_lines, runtime_identity
from neutral_request_bank import build_bank

ENTRY=Path(__file__).resolve()
WHY='固定原物名、句式及回答格式，只将一个请求 token 从 word 换为 color，在同一开放家族上检验细色词相对冻结的非色词如何移动；两种实测背景和旧问色背景分别按原材料门匹配。'
DEPS=['neutral_request_material.py','neutral_request_bank.py','neutral_request_collect.py','neutral_request_score.py','lexicon_specificity_material.py',
      'unaided_colour_run.py','unaided_colour_memory.py','real_object_color_atlas.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py']
RULE=dict(sample='53 unique original discovery families. Two 56–58-token no-answer-cue prompts per noun differ only in word/color request token (3409/1894); external modal hue scoring only. Previous 47 held families excluded, no claims about untouched families. Two additional already measured discovery reference prompts are exact output sentinels, excluded from counts.',
 capture='Single original Qwen3-14B BF16 8x80 no-thinking layout. Greedy to EOS/cap16 (EOS distinct from truncation). Input token alignment, full-vocabulary BF16, name and final position fields and native svar. Two historical sentinels match original full first-step vocabulary SHA and natural tokens to EOS. Require native B20 addition and final projection reproduce; any technical failure suspends scientific inference.',
 behaviour='Across all 53 per arm, require >=85% EOS and exactly one lowercase ASCII alphabetic word after trimming surrounding whitespace; colour >=85% ended single basic hue (grey/gray equivalent), >=65% ended human typical hue; open word >=75% ended single lowercase word outside the frozen basic and WordNet colour-word inventory. An open word can still signify a colour; exact single word, literal field membership, original uppercase and actual EOS recorded separately. Technical scores descriptive on failure. Do not screen individual examples by observed outcome.',
 primary='Fourteen complete lowercase single-token words, use each word and its three closest historically measured noncolour noun controls from 3265 before new outputs, even previously out of probability caliper. Foils structural, may repeat across targets; weight equally within each target, equal weight per target and family. Per noun shift logP(colour request) minus logP(open request); primary family contrast = mean of 14 target shifts minus the mean of the 3 matched word shifts for each target. Directional gate mean >=0.5 nat, 95% family paired 30000-bootstrap lower bound >0, exact one-sided sign test p<=.025 on abs >1e-10 (seed3266), all behaviour and calibration gates required. Show raw probabilities, all family and word contrasts, negative and zero signs, whole natural output. Fixed foils reused on both arms and old reference; no selecting on these outputs.',
 capacity='Reconstruct the original 19,936-word candidate pool and 3 stable hash buckets, all original token, length, POS and sense-bin constraints. For each of three real backgrounds independently average logP over the same 53 families then apply max gap 2.25 nats, same within-pool linear assignment costs, common mean gap <=1.25 each and >=12/14 common. Reproduce prior 7/14, per-word candidate counts and assignments exactly. Ask whether the open-word arm restores common support relative to the paired colour arm; this is a material endpoint, distinct from the family contrast. Report upper bound ignoring pool boundaries and unique assignment. No opening old held outcomes or intervention.',
 budget='Single GPU serial; reserve 3GiB on project D drive, <=16 greedy steps, stream original 40 layers per step, native vocabulary + compact states about 100MiB. Use existing batch progress logger; no model download.')

def freeze(token):
    if (D/'registration.json').is_file():print(read(D/'registration.json')['id']);return
    checked_dir(D,3*2**30,operation=TITLE)
    old=read(D/'material-preview.json');h=read(D/'history.json');assert file_sha(D/'candidate-questions.jsonl')==old['questions_sha']
    c=Client(token_file=token);found=c.request('/runs?'+urlencode(dict(method=METHOD,limit=20)))
    assert not found['total']
    for name,v in h['parents'].items():
        rec=c.request('/runs/'+v['run']+'/receipt?verify=true')
        assert rec['readback_verified'] and not rec['missing_core_roles'] and rec['receipt_sha256']==v['receipt']
    # Bind the stored baseline and the exact source answers before choosing any response candidates.
    parent=read(TARGET/'closeout.json');v=c.request('/runs/'+parent['run']+'/receipt?verify=true')
    hs={a['name']:a['sha256'] for a in v['artifacts']}
    pk=read(PREVIOUS/'population.json')['table'];source=lines(TARGET/'questions.jsonl')
    ref={q['id']:q for q in source if q['panel']=='reference' and pk[q['id']]['fit']}
    keys=sorted(ref,key=lambda k:digest([3266,k]));cal=[ref[k] for k in keys[:2]];cap=read(TARGET/'capture.json')
    files=['case_results.jsonl','questions.jsonl','capture.json',*sorted({cap['index'][r['case_id']]['file'] for r in ref.values()})]
    assert all(file_sha(TARGET/n)==hs[n] for n in files)
    save(D/'source-receipt.json',dict(run=parent['run'],receipt=parent['receipt'],files={n:hs[n] for n in files},duplicate_query=found))
    build_bank()
    qs=lines(D/'candidate-questions.jsonl');tk=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    anchors=[dict(q,condition='anchor',family=q['family_id'],answer_position=len(q['input_ids'])-1) for q in cal]
    for q in anchors+qs:
        chat=q['actual_input'];seq=q['input_ids'];name=q['noun']
        enc=tk(chat,add_special_tokens=False,return_offsets_mapping=True)
        start=chat.index(name,chat.index('object name: ')+len('object name: ')) if q['condition']=='anchor' else chat.index(name,chat.index('object called ')+len('object called '))
        end=start+len(name);span=[j for j,(a,b) in enumerate(enc.offset_mapping) if b>start and a<end]
        assert seq==enc.input_ids and len(seq)+16<=80 and chat[end]=='.' and q['answer_position']==len(seq)-1
        q.update(span=span,sites=[span[0]-1,span[-1],span[-1]+1,len(seq)-1],family_id=q['family'],frame=0,stage='open-discovery',
                 category=pk[q['id']]['category'],expected=ref[q['id']]['expected'])
    write_lines(D/'questions.jsonl',anchors+qs)
    lex=read(REQUEST/'lexicon.json')
    inventory=sorted(set(lex['basic'])|{'grey'}|{a['word'] for a in lex['words']+lex['excluded'] if a['word'].isalpha()})
    base=read((D.parent/'unaided_name_colour_memory_v1')/'protocol.json');choices=base['analysis']['selection']['choices']
    mat=dict(anchors=[q['case_id'] for q in anchors],reference={k:v['case_id'] for k,v in ref.items()},colour_words=inventory,
             questions=file_sha(D/'questions.jsonl'),bank=file_sha(D/'word-bank.json'),history=file_sha(D/'history.json'),source=file_sha(D/'source-receipt.json'))
    save(D/'seal.json',mat)
    deps={k:file_sha(ROOT/k if '/' in k else ENTRY.with_name(k)) for k in DEPS};eh=file_sha(ENTRY);qh=mat['questions']
    p=base|dict(title=TITLE,objective=WHY,principle=RULE['primary'],hypothesis='只改属性请求词，会提高细色词相对固定非色词的下一词对数优势。',alternatives='物名联想、请求类型偏好、多义词、全词表竞争、类别联想。',criteria=RULE['behaviour']+' '+RULE['primary'],entrypoint_sha256=eh,
       dataset=base['dataset']|dict(id=METHOD,revision='1',case_count=len(anchors+qs),content_sha256=qh,questions_file_sha256=qh,split_manifest_sha256=file_sha(D/'seal.json'),exposure=RULE['sample']),
       acquisition=base['acquisition']|dict(questions_file_sha256=qh,inputs_sha256=digest([q['input_ids'] for q in anchors+qs]),entrypoint_sha256=eh,
       code_sha256=digest([eh,deps]),environment_sha256=digest(runtime_identity()),generation=base['acquisition']['generation']|dict(max_new_tokens=16),
       capture=dict(layers=[0,20,39],readouts=['before noun','noun end','following period','answer position'],boundary=RULE['capture'])),
       analysis=dict(method_version=METHOD,code_sha256=digest([eh,deps]),scoring_sha256=deps['neutral_request_score.py'],
                     selection=dict(rules=RULE,dependencies=deps,choices=choices,seal=file_sha(D/'seal.json')),required_artifact_roles=['case_results','questions','results','native_field']))
    validate_plan(p);save(D/'protocol.json',p);pf=c.preflight(p);save(D/'preflight.json',pf)
    assert not any(set(r['reasons'])&{'same_analysis_key','same_acquisition_key'} for r in pf['matches'])
    reg=c.start(pf,'neutral-word-'+digest(p)[:18],'new_acquisition',WHY);save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py')
    print(reg['id'],len(qs),len(cal),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':
        from neutral_request_collect import collect
        from neutral_request_score import evaluate
        if not (D/'vocab.json').is_file():collect(ENTRY)
        evaluate()
