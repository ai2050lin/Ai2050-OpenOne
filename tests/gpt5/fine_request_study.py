"""Freeze the single-token request comparison before accessing the new colour-word outcomes."""
from pathlib import Path
import shutil
import sys
from collections import Counter
from fine_request_history import BASE,D,FINE,PILOT,REQUEST,TITLE,WHY,METHOD,ROOT,read,save,Client,checked_dir,file_sha
from unaided_colour_memory import lines,write_lines,digest,validate_plan

ENTRY=Path(__file__).resolve()
RULE=dict(
    panel='Use the 104 distinct entity families of the original 3295 request study. Both frames require the original eight-token behavior gate over all 104 objects (52 original disjoint pairs). Per frame require at least 65% correct typical-colour with EOS, 85% single basic-colour with EOS and 75% eligible naturally-ended shape answers. No conditioning on individual responses. Report all 416 inputs. Separately audit the original 80 pilot inputs and both original 8/32 token gates, retaining discovery-only status; do not combine the panels or use a later parser to rescue the gates.',
    reference='Use the historical unprompted-by-examples direct typical-colour question from 3294, frame 0, same object ID, actual name and external modal hue. This is a third phrasing asking for colour; an advantage on colour may include question-domain similarity. Use all 104 historical name states (rather than intersecting only 3567). Reuse any exact 3567 token score already archived on the same native state. Check shared 3567 names, representative/split and omissions. Pilot does not enter the model or selection. Distinguish identical-prefix condition by verifying actual input tokens and relative position of the only difference; do not retest previous hidden prefix equality.',
    lexicon='Use all and only the fourteen fixed lowercase bare single tokens in fine_colour_transfer_v1, including polysemous words. Before inference verify by retokenizing all reference and request prompts including the 80 pilot prompts; all must append exactly the archived single token on each prompt. Preserve glosses. Human typical hue available only to scorer.',
    selection='Inherit the original 3294 family split fit/eval, no family overlaps; each eligible 3295 identity once, independent of outcome. Fit matching by same human hue with >=2 discovery and >=2 evaluation identities per hue. Each evaluation wrong source is a different discovery family with same human hue; prefer same WordNet category, closest object token count, character length and stable hash. Also randomize source identity within evaluation hue. Need 24 eligible evaluation families and 3 hues per frame. Both frames must pass independently to claim cross-wording confirmation. If either fails, compute the new metrics only in individually qualified frames as limited diagnostics, with no mechanistic promotion. Keep excluded IDs, measured original basic logits, natural outputs and technical reasons in every question.',
    measurement='Only final prompt position native post-B39 BF16 through original final norm and lm_head (original batch size eight). No new full forward or generation. For each recomputed question require exact first argmax and historical 11 pooled logsumexp logits, max absolute tolerance 1e-5, input tokens and original EOS. Preserve BF16 source row references, selected scores, top tokens, ties, and hash of full reconstructed vocabulary; bound claims to calibrated quantities. Exact 3567 reused rows must additionally verify parent BF16 identity, raw logit calibration and next token. Failed behavior frames retain archived basic values only.',
    prediction='Center each 14-vector and scale to unit L2. Separately center/unit-normalize each source/attribute eleven-basic-score vector. Using only training identities with at least two training members in their human hue, compute hue-specific means of both vectors and fit a common within-hue ridge per arm (training column standard deviations, penalty 1). Subtract fitted expected fine vector from actual unit fine vector and normalize the residual to unit length per prompt (zero vector = zero). This strips common per-prompt offsets/positive gain and adjusts for the specified 11-basic linear background; does not eliminate nonlinear or semantic confounds. Source and targets never share fit and evaluation families. Freeze the neutral-reference residual forecasts and the wrong-source assignments for both requests before scoring the evaluation target profiles.',
    metrics='Per eligible evaluation family and query Q measure identity advantage I_Q = cosine(target residual_Q, own source residual) minus cosine(target residual_Q, wrong source residual), not percent variance explained. Report absolute similarities, unchanged word rank and free answer separately. Retention = mean I_shape and additional colour alignment = mean(I_color - I_shape) with paired family bootstrap 50000, two-sided familywise 95% Bonferroni over 2 metrics x 2 frames; require gains >=0.05, simultaneous lower bounds >0, within-hue multivariate source-identity permutation p<=.0125 per metric (3999 draws shared across arms). Report each claim individually and the common double-frame gate. An estimate around zero or an unqualified frame is not an equivalence test. All 14 word terms remain equally weighted. No edits or location claims.')
DEPS=('fine_request_history.py','fine_request_readout.py','fine_request_score.py','b39_color_readout.py')
def material():
    from transformers import AutoTokenizer
    from unaided_colour_memory import MODEL
    import numpy as np
    histories=read(D/'history.json')['parents']
    folders={k:ROOT/v['work'] for k,v in histories.items()}
    tokens=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    lex=read(FINE/'lexicon.json');ref=lines(FINE/'items.jsonl');fine={r['noun']:r for r in ref}
    source={r['id']:r for r in lines(BASE/'questions.jsonl') if r['frame']==0}
    questions={};audit={};panel=[]
    for tag,folder in [('request',REQUEST),('pilot',PILOT)]:
        w=folders[folder.name];qs=lines(w/'questions.jsonl');con=read(w/'conclusion.json')
        qmap={(q['id'],q['frame'],q['attribute']):q for q in qs};names=sorted({q['id'] for q in qs})
        audit[tag]=dict(names=len(names),overlap=[],frames={})
        for f in (0,1):
            if tag=='request':
                a=con['behavior'][f];n=a['n'];ok=con['technical'] and con['pairs']>=24 and all(a[k]/n>=v for k,v in [('correct',.65),('color_word',.85),('shape_noncolor',.75)])
                rec=dict(n=n,individually_passed=ok,original=a,budget=8)
            else:
                a=[v for v in con['conditions'] if v['frame']==f]
                budgets=[t for t in (8,32) if all(v['passed'] for v in a if v['cap']==t)]
                rec=dict(n=len(names),individually_passed=bool(budgets),original=a,budget=min(budgets) if budgets else None)
            audit[tag]['frames'][str(f)]=rec
        for i in names:
            original=source[i];name=original['noun']
            if name in fine:
                same=fine[name]
                assert same['R']==original['expected']
                audit[tag]['overlap'].append(dict(noun=name,representative=same['primary'],split=same['split']))
            for f in (0,1):
                a,b=[qmap[i,f,attr] for attr in ('color','shape')]
                delta=[j for j,(x,y) in enumerate(zip(a['input_ids'],b['input_ids'],strict=True)) if x!=y]
                assert len(delta)==1 and delta[0]>max(a['span'])
                for q in (a,b):
                    assert q['noun']==name and q['family_id']==original['family_id'] and q['expected']==original['expected']
                    assert tokens.decode([q['input_ids'][delta[0]]]).strip()==q['attribute']
                    q=dict(q,panel=tag,request_index=delta[0],old_split=original['stage'])
                    panel.append(q)
        if tag=='request':
            questions={i:source[i] for i in names}
    for q in panel+list(questions.values()):
        assert q['input_ids']==tokens.encode(q['actual_input'],add_special_tokens=False)
        for w in lex['words']:
            assert tokens.encode(q['actual_input']+w['word'],add_special_tokens=False)==q['input_ids']+[w['id']]
    assert len(questions)==len({q['family_id'] for q in questions.values()})
    train=[q for q in questions.values() if q['stage']=='fit']
    test=[q for q in questions.values() if q['stage']=='eval']
    assert not {q['family_id'] for q in train}&{q['family_id'] for q in test}
    hc=Counter(q['expected'] for q in test);matches={}
    for i,q in questions.items():
        peers=[r for r in train if r['expected']==q['expected'] and r['family_id']!=q['family_id']]
        reasons=[]
        if q['stage']!='eval':reasons.append('发现家族')
        if len(peers)<2:reasons.append('同基本色发现供体不足两族')
        if hc[q['expected']]<2:reasons.append('同基本色复核家族不足两族')
        order=lambda r:(r['category']!=q['category'],abs(len(r['span'])-len(q['span'])),abs(len(r['noun'])-len(q['noun'])),digest([3260,i,r['id']]))
        donor=min(peers,key=order) if peers else None
        matches[i]=dict(eligible=not reasons,reasons=reasons,donor=donor['id'] if donor else None,nfit=len(peers),neval=hc[q['expected']])
    audit['family_counts']=dict(fit=len(train),eval=len(test),eligible=sum(v['eligible'] for v in matches.values()))
    write_lines(D/'panel.jsonl',panel);write_lines(D/'reference.jsonl',list(questions.values()))
    save(D/'material.json',audit);save(D/'matches.json',matches);shutil.copyfile(FINE/'lexicon.json',D/'lexicon.json')
    return audit

def freeze(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    h=read(D/'history.json');assert h['queries'][0]['total']==0
    checked_dir(D,2*2**30,operation=TITLE)
    a=material()
    deps={n:file_sha(ENTRY.with_name(n)) for n in DEPS}
    files={n:file_sha(D/n) for n in ('panel.jsonl','reference.jsonl','material.json','matches.json','lexicon.json','history.json')}
    sel=dict(rules=RULE,files=files,dependencies=deps)
    p=read(REQUEST/'protocol.json');code=file_sha(ENTRY)
    plan=p|dict(title=TITLE,objective=WHY,principle=RULE['prediction'],hypothesis='物名特有的细色词方向在形状请求中仍可测，明确问色时进一步增强。',criteria=RULE['metrics'],alternatives=RULE['selection'],entrypoint_sha256=code,
        execution_args=['run'],analysis=dict(method_version=METHOD,selection=sel,code_sha256=digest([deps,code]),scoring_sha256=deps['fine_request_score.py'],required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(plan);save(D/'protocol.json',plan);shutil.copyfile(REQUEST/'questions.jsonl',D/'questions.jsonl')
    c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    rid=h['parents'][REQUEST.name]['run']
    assert any(m['run_id']==rid and 'same_acquisition_key' in m['reasons'] for m in pf['matches']) and not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=c.start(pf,'fine-request-'+digest(plan)[:18],'analysis_only',WHY,rid);save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py')
    print(reg['id'],a['family_counts'],flush=True)

def run():
    p=read(D/'protocol.json');s=p['analysis']['selection']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and digest(p)==read(D/'preflight.json')['plan_sha256']
    assert read(D/'registration.json')['state']=='running'
    assert all(file_sha(D/n)==h for n,h in s['files'].items()) and all(file_sha(ENTRY.with_name(n))==h for n,h in s['dependencies'].items())
    from fine_request_readout import collect
    from fine_request_score import score
    collect();score()
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':run()
