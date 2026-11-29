"""Native crossed language study on disjoint, previously exposed discovery names."""
from collections import Counter
from math import comb
from pathlib import Path
from unittest.mock import patch
import os
import shutil
import sys

from unaided_bilingual_colour import (OUT as PREV, FRAMES, POSITIONS, LANGS, ROOT, MODEL, checked_dir,read,save,digest,file_sha,
    lines,write_lines,validate_plan,runtime_identity)
from human_typical_colour import QWEN

OUT=PREV.parent/'unaided_yellow_factorial_v1'
ENTRY=ROOT/'tests/gpt5/unaided_yellow_factorial.py'
PARENT=Path(read(PREV/'work.json')['work'])
METHOD='unaided-colour-input-output-language-yellow.v1'
WHY='在完全不重叠的已曝光发现家族上正交改变提问和回答语言，区分非黄色参照物被答成黄与哪种语言操作相联系；复用上一轮真实基线。'
CN=[('物品名称：','。它通常是什么颜色？请用 ', ' 回答，只写颜色词。'),
    ('一位访客在日常事物指南中读到了这个名称：','。请想象一个普通实例在日光下的样子。它的典型颜色是什么？请用 ', ' 回答，只写颜色词。')]
RULES=dict(panel='Phase 3193 fit only, exclude every 3200 family; never read lockboxes or select on prior model answers. One noun per family. Prioritize yellow within family because positives scarce, then fixed digest. All remaining families included for primary family-equal false-positive endpoint. Modal share below .8 marks less consensual human references; retain and describe both bands. Secondary balanced subset matches each yellow family to one distinct non-yellow family of same archived coarse category, preferring same consensus band then smallest share difference then digest; never substitute a nonmatch.',
    input='Full crossing of two wording pairs, English/Chinese question, English/Chinese requested output. English question is exactly the corresponding Phase 3200 template. Chinese instructions are new translations, retaining the English noun and exact Latin cue English or Chinese. Within each translated pair only the single answer-language token changes; question-language comparison changes wording and tokenization. No answer, sample, choices or external document. Take last overlapping token of colour mention before the language tag. One unperturbed BF16 CUDA greedy run, maximum 16 tokens, same decoder and output parser as parent.',
    primary='On every non-yellow family, Y=1 if EOS + recognized yellow word in the requested language, 0 otherwise (also separately report yellow in either language, off-language, unparsed, missing EOS and valid-only denominators). Average two frames within family. O=mean over question languages of Chinese minus English output. Q=mean over output languages of Chinese minus English question. I=difference of the two output contrasts (Chinese question minus English question). Independent family signs in 19999 seeded sign-flip draws, plus one correction. O one-sided positive, Q and I two-sided; Holm across these three. A meaningful output excess requires O>=.15, adjusted p<=.05, both wording-specific mean O>0. A relevant Q or I requires |mean|>=.15 and adjusted p<=.05. Small nonsignificant estimates do not establish absence; fixed-wording, discovery-family association only.',
    gates='At least 36 non-yellow and four yellow families, both human-consensus bands. Before inference compute 80% design sensitivity under illustrative pure-switch model (a fraction p flips only with output language in both questions and frames, others unchanged, no reverse). Conservative one-sided alpha=.05/3 sign test requires 6 positive discordant families; minimal p achieving binomial Pr(K>=6)>=.80 reported. If insufficient run material audit only, no GPU. Each of 8 cells requires 90% EOS, 85% requested-language basic-term format, 65% reference hit; per question language and frame require both outputs correct on >=60% families. Meaningful excess and behavior are independent results. No activation intervention. CI = whole-family percentile bootstrap 10000 draws, explicitly descriptive and potentially degenerate if sparse.',
    baseline='Report Phase 3200 false yellow in its English-question output-language pairs side by side. Original and new panels are different populations; never pool baselines or treat prior observations as this panel. Preserve every mixture, counterexample and incomplete term.')

def panel():
    old={q['family_id'] for q in lines(PARENT/'questions.jsonl')}
    avail=[q for q in lines(QWEN/'questions.jsonl') if q['stage']=='fit' and q['frame']==0 and q['family_id'] not in old]
    by={}
    for r in sorted(avail,key=lambda r:(r['expected']!='yellow',digest([3201,r['id']]))):
        by.setdefault(r['family_id'],r)
    selected=sorted(by.values(),key=lambda r:digest([3201,r['family_id']]))
    yellow=[r for r in selected if r['expected']=='yellow'];neg=[r for r in selected if r['expected']!='yellow'];matched=[]
    available=neg.copy()
    for r in yellow:
        opts=[x for x in available if x['category']==r['category']]
        if not opts:continue
        other=min(opts,key=lambda x:((max(x['reference'])<.8)!=(max(r['reference'])<.8),abs(max(x['reference'])-max(r['reference'])),digest(x['id'])))
        matched.append([r['family_id'],other['family_id']]);available.remove(other)
    n=len(neg);critical=next(k for k in range(1,20) if .5**k<=.05/3)
    def power(p):return sum(comb(n,k)*p**k*(1-p)**(n-k) for k in range(critical,n+1))
    mde=next((i/1000 for i in range(1,1001) if power(i/1000)>=.8),None)
    ok=n>=36 and len(yellow)>=4 and {max(r['reference'])<.8 for r in selected}=={False,True}
    return selected,dict(families=len(by),yellow=len(yellow),non_yellow=n,matched=matched,critical=critical,
        sensitivity_80=mde,power_at_20pp=power(.2),gate=ok,nonoverlap=not old.intersection(by))

def freeze():
    from transformers import AutoTokenizer
    hist=read(OUT/'history.json');assert hist['queries'][0]['total']==0
    for d in (PARENT,QWEN):
        assert all(file_sha(d/n)==sha for n,sha in hist['parents'][d.name]['files'].items())
    checked_dir(OUT,4*2**30,operation='无档案问答语言正交实验')
    selected,info=panel();save(OUT/'panel.json',info)
    if not info['gate']:raise ValueError('材料门未过，保留材料审核。')
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);qs=[]
    for r in selected:
        for f in range(2):
            for ai,ask in enumerate(LANGS):
                pre,suffix,tail=(FRAMES if ai==0 else CN)[f];pair=[]
                for lang in LANGS:
                    prompt=pre+r['noun']+suffix+lang+tail
                    chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True);start=chat.index(prompt)+len(pre);end=start+len(r['noun'])
                    def span(a,b):return [i for i,(s,t) in enumerate(enc.offset_mapping) if s<b and t>a]
                    loc=chat.index(lang,end);noun=span(start,end);word='color' if ai==0 else '颜色'
                    ci=chat.rindex(word,end,loc);cue=span(loc,loc+len(lang));assert len(cue)==1
                    sites=[noun[-1],span(ci,ci+len(word))[-1],cue[0],len(enc.input_ids)-1]
                    pair.append(dict(id=r['id'],case_id=f"{r['id']}/{f}/{ask}/{lang}",noun=r['noun'],family_id=r['family_id'],
                        expected=r['expected'],category=r['category'],reference=r['reference'],stage='discovery',frame=f,ask=ask,language=lang,
                        prompt=prompt,actual_input=chat,input_ids=enc.input_ids,span=noun,sites=sites))
                assert pair[0]['sites']==pair[1]['sites'] and [i for i,(x,y) in enumerate(zip(pair[0]['input_ids'],pair[1]['input_ids'],strict=True)) if x!=y]==[pair[0]['sites'][2]]
                qs+=pair
    write_lines(OUT/'questions.jsonl',qs);h=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY)
    dep={n:file_sha(ENTRY.with_name(n)) for n in ('unaided_yellow_score.py','unaided_bilingual_score.py','unaided_colour_run.py','unaided_colour_memory.py','real_object_color_atlas.py')}
    dep['tests/glm5/kv_bf_q14.py']=file_sha(ROOT/'tests/glm5/kv_bf_q14.py');prior=read(PARENT/'protocol.json');a=prior['acquisition'];old=prior['analysis']
    p=prior|dict(title='无档案物名问答语言的正交对照与非黄误答黄',objective=WHY,principle=RULES['input'],hypothesis='改用中文回答会在两个提问语言下增加非黄物体的黄色误报。',alternatives=RULES['baseline'],criteria=RULES['primary'],entrypoint_sha256=code,execution_args=['run'],
        dataset=prior['dataset']|dict(id=METHOD,revision=h,content_sha256=h,questions_file_sha256=h,case_count=len(qs),split_manifest_sha256=digest([q['family_id'] for q in selected]),exposure=RULES['panel']),
        acquisition=a|dict(entrypoint_sha256=code,questions_file_sha256=h,inputs_sha256=digest([q['input_ids'] for q in qs]),seed=3201,
            code_sha256=digest(dep),environment_sha256=digest(runtime_identity()),generation=a['generation']|dict(width=((max(len(q['input_ids']) for q in qs)+31)//16)*16)),
        analysis=old|dict(method_version=METHOD,code_sha256=digest(dep),scoring_sha256=digest([RULES,dep['unaided_yellow_score.py']]),
            selection=dict(rules=RULES,dependencies=dep,choices=old['selection']['choices'],panel=info,history=file_sha(OUT/'history.json'))))
    validate_plan(p);save(OUT/'protocol.json',p);print(info,len(qs),flush=True)

def execute():
    import unaided_colour_run as runner
    from unaided_yellow_score import score
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for p in (rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',OUT/'history.json',OUT/'registration.json',OUT/'panel.json'):shutil.copyfile(p,w/p.name)
    assert read(w/'registration.json')['id']==read(rc/'review.json')['server_run_id']
    with patch.object(runner,'D',w),patch.object(runner,'ENTRY',ENTRY):runner.collect()
    os.lseek(1,0,os.SEEK_END);meta=read(w/'native.json');meta['positions']=POSITIONS;save(w/'native.json',meta);score(w)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()
