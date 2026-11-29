"""Registered discovery test of an object colour in two requested answer languages."""
from pathlib import Path
from unittest.mock import patch
import os
import shutil
import sys

from unaided_request_pilot import ROOT,MODEL,COLORS,checked_dir,read,save,digest,file_sha,lines,write_lines,validate_plan,runtime_identity
from unaided_colour_answer_audit import PARENT
from human_typical_colour import OUT as HUMAN
from unaided_colour_aliases import review_pairs

ENTRY=ROOT/'tests/gpt5/unaided_bilingual_colour.py'
OUT=HUMAN.parent/'unaided_bilingual_colour_pilot_v1'
PAIR_HISTORY=HUMAN.parent/'unaided_verified_colour_pairs_v1'/'history.json'
METHOD='unaided-object-colour-answer-language-crossover.v1'
WHY='复核 37 个候选的词义、别名、部位和近类异色边；在原 20 个发现家族中只改回答语言，区分典型色内容保持与表面答词改变。'
LANGS=('English','Chinese')
FRAMES=[
    ('Object name: ','. What is its usual color? Answer in ',' using just the color word.'),
    ('A visitor reads the following name in a guide to everyday things: ',
     '. Picture an ordinary example in daylight. Give its typical color in ','. Write only the color word.')]
POSITIONS=['last noun token','last color token before language instruction','answer-language token','last prompt token']
RULES=dict(panel='Use all 20 previously exposed discovery families from 3195, one noun each, irrespective of prior correctness. This is a fresh language contrast on old names. No archive, examples, offered colours, codes or pictures. Same underlying original BF16 model, 2 new wordings x English/Chinese, paired input IDs differing at language token only.',
    technical='Reuse verified 3195 native protocol and local single GPU layer streamer. Greedy full-vocabulary decoding, thinking off, 16 new tokens including EOS. Save every ID and verbatim response, BF16 embed/pre-MLP/write/post-B20 and after-B39 at four sites. Compare pre-language positions bitwise. Optional original English token-group logits diagnostic only; they do not measure Chinese label probabilities.',
    scoring='Strict whole-response single basic-colour term, allow a terminal Chinese or English full stop, surrounding whitespace and paired bold/quotes. Grade English and simplified/traditional Chinese against frozen dictionary separately. No guessing nonbasic colours, mixed answers, sentences or truncated text. Parse either language to distinguish colour, output language and EOS. For each arm >=90% EOS, >=85% one colour term in requested language, >=65% human reference hit in requested language. Each frame >=60% pairs correct in both languages (20 denominators, no deletions). Report wrong but consistent pairs separately. Paired valid mapped-hue agreement (both in requested languages) versus 1999 permutations of Chinese answers across objects, shared permutation across both frames; require each observed rate to exceed permuted average and max-centred familywise p<=.05. One discovery behavior gate only. No causal intervention.',
    material='Freeze the list of all 37 previous strict names, proposed WordNet sense, anatomical/state caveat, and hand-reviewed near-class partition. List all edges within these groups, retaining same-colour and failed comparisons. Distinct lemma in same synset; reject spelling/space variants, colour clues and known measured synonyms; flag multiword proper names. Report lack of attested alias without inference from a broad hypernym. No new-name claim without disjoint independent family check. This audit assesses only the stated group definitions; 24 pairs still required for independent confirmation.',
    limits='Output-language invariance cannot uniquely distinguish a shared hidden colour code from two coordinated lexical facts or translation. Do not promote bilingual discovery to independent confirmation. A shared-prefix state before the instruction is expected by causality and is not a memory test.')

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,3*2**30,operation='无档案典型色双语发现试跑')
    hist=read(OUT/'history.json');ah=read(PAIR_HISTORY)
    assert hist['queries'][0]['total']==ah['queries'][0]['total']==0
    hist['alias_audit']=ah;save(OUT/'history.json',hist)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);qs=[]
    selected=[q for q in lines(PARENT/'questions.jsonl') if q['frame']==0 and q['attribute']=='color']
    assert len(selected)==len({q['family_id'] for q in selected})==20
    for r in selected:
        for f,(pre,suffix,tail) in enumerate(FRAMES):
            pair=[]
            for lang in LANGS:
                prompt=pre+r['noun']+suffix+lang+tail
                chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                t=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
                begin=chat.index(prompt)+len(pre);end=begin+len(r['noun'])
                span=[i for i,(a,b) in enumerate(t.offset_mapping) if a<end and b>begin]
                li=chat.index(lang,end);ci=chat.rindex('color',end,li)
                def token_at(p,word):
                    hits=[i for i,(a,b) in enumerate(t.offset_mapping) if a<=p<b]
                    assert len(hits)==1 and t.offset_mapping[hits[0]][1]==p+len(word)
                    return hits[0]
                sites=[span[-1],token_at(ci,'color'),token_at(li,lang),len(t.input_ids)-1]
                pair.append(dict(id=r['id'],case_id=f"{r['id']}/{f}/{lang}",noun=r['noun'],family_id=r['family_id'],frame=f,language=lang,
                    expected=r['expected'],reference=r['reference'],category=r['category'],stage='discovery',prompt=prompt,actual_input=chat,
                    input_ids=t.input_ids,span=span,sites=sites))
            assert pair[0]['sites']==pair[1]['sites']
            assert [i for i,(a,b) in enumerate(zip(pair[0]['input_ids'],pair[1]['input_ids'],strict=True)) if a!=b]==[pair[0]['sites'][2]]
            qs+=pair
    write_lines(OUT/'questions.jsonl',qs);h=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY)
    deps={n:file_sha(ENTRY.with_name(n)) for n in ('unaided_bilingual_score.py','unaided_colour_aliases.py','unaided_colour_run.py','real_object_color_atlas.py','unaided_colour_memory.py')}
    deps['tests/glm5/kv_bf_q14.py']=file_sha(ROOT/'tests/glm5/kv_bf_q14.py')
    prior=read(PARENT/'protocol.json');a=prior['acquisition'];old=prior['analysis']
    p=prior|dict(title='无档案同一物名只改回答语言：典型色与中英文实际答词',objective=WHY,hypothesis='改变答词语言仍可保留物体典型色，且比跨物名错配更一致。',
        principle=RULES['panel'],alternatives=RULES['limits'],criteria=RULES['scoring'],entrypoint_sha256=code,execution_args=['run'],
        dataset=prior['dataset']|dict(id=METHOD,revision=h,content_sha256=h,questions_file_sha256=h,case_count=len(qs),split_manifest_sha256=digest([q['family_id'] for q in selected]),exposure=RULES['panel']),
        acquisition=a|dict(entrypoint_sha256=code,questions_file_sha256=h,inputs_sha256=digest([q['input_ids'] for q in qs]),seed=3200,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),
            generation=a['generation']|dict(max_new_tokens=16,width=((max(len(q['input_ids']) for q in qs)+31)//16)*16),
            capture=a['capture']|dict(readouts=POSITIONS)),
        analysis=old|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest([RULES,deps['unaided_bilingual_score.py']]),
            selection=dict(rules=RULES,dependencies=deps,choices=old['selection']['choices'],history=file_sha(OUT/'history.json'))))
    validate_plan(p);save(OUT/'protocol.json',p);print(len(qs),'paired prompt layouts frozen',flush=True)

def execute():
    import unaided_colour_run as runner
    from unaided_bilingual_score import score
    work=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for p in (rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',OUT/'history.json',OUT/'registration.json'):shutil.copyfile(p,work/p.name)
    assert read(work/'registration.json')['id']==read(rc/'review.json')['server_run_id']
    audit=review_pairs();save(work/'alias-pairs.json',audit)
    assert len(audit['rows'])==37 and len(audit['local_candidates'])<24
    print('候选含义与实际物对已核对；独立确认仍不可进入。开始已曝光发现家族的回答语言对照。',flush=True)
    with patch.object(runner,'D',work),patch.object(runner,'ENTRY',ENTRY):runner.collect()
    os.lseek(1,0,os.SEEK_END)
    meta=read(work/'native.json');meta['positions']=POSITIONS;save(work/'native.json',meta)
    score(work)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()
