"""Freeze contextual token eligibility and the cross-spelling comparisons."""
from collections import Counter,defaultdict
from pathlib import Path
import shutil
import sys
from fine_spelling_history import D,REQUEST,FINE,ROOT,METHOD,TITLE,WHY,Client,read,save,checked_dir,file_sha
from unaided_colour_memory import lines,write_lines,MODEL,digest,validate_plan

ENTRY=Path(__file__).resolve()
FORMS=('lower','title','space_lower','space_title')
RULE=dict(
    unit='Identical original input token IDs, read immediately before generation using original 14 external lexemes in order. Evaluate lowercase, initial uppercase, one ASCII leading space plus each casing. For all open original prompt rows concatenate the exact surface, retokenize and require original prefix preserved, exact suffix decoding and one stable ID for that form across prompts. Record other reachable multi-token sequences, ambiguous ID assignments and prefix changes. Do not use a multi-token first piece as a full-word score; report exact realized whole generated answers and first-ID versus full-sequence starts separately. No teacher forcing or new generation in this run. Classify actual output under frozen spelling literally with original EOS. Keep legacy grading and unknowns.',
    sample='Use all archived 3567 vocabulary rows and all individually eligible 3568 native states. Keep every 3568 input including long and pilot behaviour failures, with generation and absence reasons; no extra projection for unqualified frames. Compare panels independently on inherited fit/eval family assignments, exact same-human-hue wrong donors and old behavior gates. Count shared actual inputs once for coverage. Both request wordings must pass to generalize across frames. No new identities.',
    target='Primary unspaced lower/title intersection. Require >=12 of original 14 distinct words, >=24 eligible held families and >=3 hues; if 6-11 words allow explicitly subset-only descriptive diagnostics with no full preregistered pass; below 6 no inferential comparisons. Entire 14-word claim requires all 14. Retain spelling-specific and multi-token missing values. At 47 families standard error of a paired mean is observed SD/sqrt(47), nominal two-sided 80% power for a single comparison approximately 0.41 paired SD (pre-correction); smallest effect of interest 0.05 cosine units. Four-form pooled logsumexp is secondary, computed only for words with all four valid IDs, unique IDs only. For single-form space controls use exact original word membership and report coverage. Do not choose the intersection from scores.',
    nuisance='Use the 3568 train-only residual estimator per arm and form: demean and unit-normalize each prompt fine-word vector, regress out train human hue mean and its standardized within-hue 11-basic-score direction (ridge alpha 1), renormalize residual. Use precisely the same intersecting lexical coordinates for all lower/title and matched same-form comparisons, including controls. Freeze source direction vectors (both forms and donor matches) before evaluating target errors. All coefficients on training families only. Shared word meaning is not identifiable from token spelling association.',
    contrasts='In 3568 the source is the independent historical colour question. For each qualified request frame compare source lower→target title and title→lower, plus lower→lower and title→title. Same-spelling arms are controls only. Per family I_q = cosine(own source,target q) minus cosine(frozen same-hue wrong source,target q). For each crossed direction test I_shape (retention) and I_color-I_shape (additional request gain), and report raw within-word Spearman, first-ranked ties/hits, both same-form arms and paired departures vs target-matched source spelling. In 3567 separately compute same-hue advantage and raw ranking in both inherited prompt directions and both crossed forms as auxiliary replication of lexical transfer; not independent of 3568. Grouped-four-form and leading-space comparisons are descriptive when >=6 identical lexical coordinates available.',
    tests='Each primary mean must be >=.05 with multiplicity-adjusted lower CI >0; bootstrap paired evaluation families 30000 draws, two-sided 95% Bonferroni over 2 potential frames x 2 crossed forms x 2 quantities. Compare zero, shuffle source noun identities within evaluation hue (wrong donor fixed) and independently shuffle lexical coordinate labels on own and wrong source together with the same draw for both target requests. For each null 3999 deterministic draws; one-sided p<=.00625 on both. The two sources and all metrics use identical resamples per panel. Retain failures, per-family exceptions and baseline strengths. No causal claim; no equivalence-to-same-spelling claim without a separate equivalence test.')
DEPS=['fine_spelling_history.py','fine_spelling_readout.py','fine_spelling_score.py','fine_request_score.py','b39_color_readout.py']

def spelling(w,form):
    return (' ' if form.startswith('space') else '')+(w.capitalize() if form.endswith('title') else w)

def contextual_material():
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    words=[x['word'] for x in read(FINE/'lexicon.json')['words']]
    cases=lines(REQUEST/'readouts.jsonl')+lines(FINE/'case_results.jsonl')
    prefixes={tuple(r['input_ids']):r['actual_input'] for r in cases}
    observed={w:{f:Counter() for f in FORMS} for w in words}
    for prefix,prompt in prefixes.items():
        assert tuple(t.encode(prompt,add_special_tokens=False))==prefix
        for w in words:
            for f in FORMS:
                surface=spelling(w,f);complete=t.encode(prompt+surface,add_special_tokens=False)
                ok=tuple(complete[:len(prefix)])==prefix
                tail=tuple(complete[len(prefix):]) if ok else ()
                assert not tail or t.decode(tail,skip_special_tokens=False)==surface
                observed[w][f][tail]+=1
    material={}
    for w,forms in observed.items():
        material[w]={}
        for f,values in forms.items():
            uniform=next(iter(values)) if len(values)==1 else ()
            material[w][f]=dict(text=spelling(w,f),id=uniform[0] if len(uniform)==1 else None,
                sequences=[dict(ids=list(ids),prefix_preserved=bool(ids),prefix_count=n) for ids,n in values.items()],
                reason=None if len(uniform)==1 else ('完整拼写需多个 token' if uniform else '前缀重分词或后缀序列不一致'))
    ids=[r['id'] for v in material.values() for r in v.values() if r['id'] is not None]
    assert len(set(ids))==len(ids)
    def common(forms):return [w for w in words if all(material[w][f]['id'] is not None for f in forms)]
    info=dict(forms=list(FORMS),words=words,mapping=material,common=common(FORMS[:2]),all_four=common(FORMS),unique_prompts=len(prefixes),rows=len(cases))
    save(D/'spelling.json',info)
    return info

def freeze(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    checked_dir(D,2*1024**3,operation=TITLE)
    h=read(D/'history.json');assert h['queries'][0]['total']==0
    info=contextual_material()
    deps={n:file_sha(ENTRY.with_name(n)) for n in DEPS};code=file_sha(ENTRY)
    sel=dict(rules=RULE,dependencies=deps,history=file_sha(D/'history.json'),spelling=file_sha(D/'spelling.json'))
    plan=read(REQUEST/'protocol.json')|dict(title=TITLE,objective=WHY,principle=RULE['nuisance'],hypothesis='固定词义和身份后，两个大小写方向仍保留问形状的同物优势与问色的额外增量。',criteria=RULE['tests'],alternatives=RULE['target'],entrypoint_sha256=code,execution_args=['run'],
        analysis=dict(method_version=METHOD,selection=sel,code_sha256=digest([code,deps]),scoring_sha256=deps['fine_spelling_score.py'],required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(plan);save(D/'protocol.json',plan);shutil.copyfile(REQUEST/'questions.jsonl',D/'questions.jsonl')
    c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    parent=h['parents'][REQUEST.name]['run']
    assert any(x['run_id']==parent and 'same_acquisition_key' in x['reasons'] for x in pf['matches']) and not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    a=c.start(pf,'spelling-'+digest(plan)[:18],'analysis_only',WHY,parent);save(D/'registration.json',a);shutil.copyfile(ENTRY,D/'test.py')
    print(a['id'],len(info['common']),len(info['all_four']),flush=True)

def run():
    p=read(D/'protocol.json');s=p['analysis']['selection']
    assert digest(p)==read(D/'preflight.json')['plan_sha256'] and p['entrypoint_sha256']==file_sha(ENTRY)
    assert all(file_sha(ENTRY.with_name(n))==v for n,v in s['dependencies'].items()) and file_sha(D/'spelling.json')==s['spelling'] and file_sha(D/'history.json')==s['history']
    assert read(D/'registration.json')['state']=='running'
    from fine_spelling_readout import collect
    from fine_spelling_score import score
    collect();score()
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':run()
