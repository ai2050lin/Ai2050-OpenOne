"""Re-use released native logits to test predeclared brown-versus-default margins."""
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from unaided_pear_alias import ROOT,OUT as PARENT,OLD,PARENT_ID,MODEL,checked_dir,digest,file_sha,read,save,lines,write_lines,validate_plan
from deploy.test_archive_client import Client
from real_object_color_material import COLORS

ENTRY=ROOT/'tests/gpt5/unaided_pear_margin.py'
OUT=PARENT.parent/'unaided_pear_margin_v1'
WORK=ROOT/read(PARENT/'closeout.json')['work']
METHOD='unaided-pear-brown-relative-score.v1'
WHY='相同首选色下，复用真实异名的首步全词表，量化 Bosc 相对 Bartlett 的棕色优势及颜色特异性；另列原布局类别基线和可公开的品种正例候选。'
RULES=dict(
    exposure='Analysis only. Original raw answers and winners exposed. Twelve indexed alias cases, two repeat bridges, two frames and two stages. New score contrasts not inspected before registration. One crop, two real cultivars. Discovery numbers only; leave all sealed items, output interventions and stored-weight hypotheses closed.',
    score='Use complete native first-step BF16 logits at actual last prompt token; each of 11 English basic hues uses the archived tokenizer single-token versions (lowercase or capitalized, with and without initial space; gray includes grey). L(h)=logsumexp(logit[t] for distinct t of hue h). Primary M=L(brown)-L(green if firm else yellow). Specificity S=L(brown)-logsumexp(L(c) for all ten other hues). Independent numerical check via variant probability masses; report exact lowercase-only sensitivity, measured normalized whole-vocabulary mass of brown and ranks. These are first-token measurements; do not infer full-answer probability.',
    comparisons='For each fixed frame/state: each Bosc alias minus Williams Bon Chretien, with identical right-padded width, absolute start and answer format. Token lengths may differ. Do not treat two synonyms as independent objects. Strong default account predicts zero additional preference, name-sensitive account predicts positive deltas in each cell. Print every delta, including sign/ties.',
    gate='Pilot criterion per alias: all four cells have delta M >=0.5 logit, positive delta S and positive delta M on the standalone lowercase spellings. Joint descriptive gate requires both aliases. Threshold 0.5 is a prospective practical margin (odds x1.65), not an estimate of BF16 error or population significance. Independently retain original yes/no full-answer and identity gates; never upgrade those via scoring. If sign inconsistent or no robust margin, close this panel for broad claims. Missing EOS or changed stage winner fails primary and is retained.',
    layouts='Older left-padded common name and crop-only stage runs: report own 11 archived logsumexp scores and within-old-layout comparisons separately. Compare two exact-prompt bridge score differences to document sensitivity, never subtract an old category row from a new alias as a semantic effect.',
    screening='Independent discovery material audit only, not a blind test: use only released calibration/discovery cases and matching released controls in produce-state parent. For each cultivar require cultivar-only exact recognized crop by original equivalences, all four paired strict hues correct with EOS, and strict named accuracy better than crop+stage in both frames with at least one actual disagreement per frame. Log remaining candidates and near misses separately. Multiple genuine names for a cultivar require external reference and explicit native market-name/cultivar evidence for distinct names; crop labels alone do not qualify. Never weaken a screen to obtain a positive. No new GPU.')

def history(token):
    checked_dir(OUT,256*2**20,operation='查重并冻结梨异名输出分数复算')
    client=Client(token_file=token);replies=[]
    for field,term in [('method',METHOD),('q','梨品种'),('q','首步分'),('q','棕色'),('q','Hass'),('q','Fuerte'),('q','果皮'),('q','同物双真名'),('q','异名')]:
        r=client.request('/runs?'+urlencode({field:term,'limit':35}))
        replies.append(dict(term=term,total=r['total'],hits=[[x['id'],x['plan']['title']] for x in r['items']]))
    parents={}
    for rid,folder,names in [(read(PARENT/'closeout.json')['run'],WORK,
        ['questions.jsonl','case_results.jsonl','parent-cases.jsonl','protocol.json','native.json','native-answers.jsonl','validation.json','物品原值-3D.html','view-check.json',*read(WORK/'native.json')['files']]),
        (PARENT_ID,OLD,['questions.jsonl','case_results.jsonl','protocol.json','calibration-provenance.json','produce-state-report.md'])]:
        receipt=client.request('/runs/'+rid+'/receipt?verify=true')
        assert receipt['readback_verified'] and not receipt['missing_core_roles']
        hashes={x['name']:x['sha256'] for x in receipt['artifacts']}
        assert all(file_sha(folder/n)==hashes[n] for n in names)
        parents[rid]=dict(receipt=receipt['receipt_sha256'],files={n:hashes[n] for n in names})
    save(OUT/'history.json',dict(queries=replies,parents=parents,why=WHY,scope='Searchable registered metadata and released calibration/discovery only.'))
    print([(q['term'],q['total']) for q in replies],flush=True)

def freeze(token):
    from transformers import AutoTokenizer
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    choices=read(OLD/'protocol.json')['analysis']['selection']['choices']
    forms={}
    for colour,ids in zip(COLORS,choices,strict=True):
        forms[colour]=[]
        for word in ([colour,'grey'] if colour=='gray' else [colour]):
            for spelling in (word,' '+word,word.capitalize(),' '+word.capitalize()):
                tokens=tok.encode(spelling,add_special_tokens=False)
                if len(tokens)==1:forms[colour].append(dict(text=spelling,id=tokens[0]))
        assert sorted({r['id'] for r in forms[colour]})==ids
        assert forms[colour][0]['text']==colour
    qs=lines(WORK/'questions.jsonl');shutil.copyfile(WORK/'questions.jsonl',OUT/'questions.jsonl')
    pairs=[dict(alias=a,frame=f,state=s,candidate=f'{a}/colour/{f}/{s}',baseline=f'williams/colour/{f}/{s}',stage_winner=('green','yellow')[s],
                direction='higher for brown against both stage winner and other colours') for a in ('apremont','calebasse') for f in (0,1) for s in (0,1)]
    assert {k for r in pairs for k in (r['candidate'],r['baseline'])}=={q['case_id'] for q in qs if q['task']=='colour'}
    save(OUT/'frozen-comparisons.json',dict(pairs=pairs,forms=forms,independent_crops=1,zero_additional_samples=True,preregistered_rules=RULES))
    deps={s.name:file_sha(s) for s in (ENTRY,ENTRY.with_name('unaided_pear_margin_score.py'))}
    parent=read(PARENT/'closeout.json')['run'];p=read(WORK/'protocol.json')
    plan=p|dict(title='最终都答绿或黄时，Bosc 异名是否系统提高棕色的首步相对分',objective=WHY,principle=RULES['score'],hypothesis='Bosc 的真实异名在两种问法和两个成熟阶段都提高棕色的相对分。',criteria=RULES['gate'],alternatives=RULES['layouts'],entrypoint_sha256=file_sha(ENTRY),execution_args=['analyse'],
        analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest(RULES),required_artifact_roles=['questions','case_results','results','native_field'],
        selection=dict(deps=deps,history=file_sha(OUT/'history.json'),comparison=file_sha(OUT/'frozen-comparisons.json'),parent=parent,older=PARENT_ID,rules=RULES)))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    client=Client(token_file=token);pre=client.preflight(plan);save(OUT/'preflight.json',pre)
    assert any(m['run_id']==parent and 'same_acquisition_key' in m['reasons'] for m in pre['matches'])
    assert not any('same_analysis_key' in m['reasons'] for m in pre['matches'])
    reg=client.start(pre,'pear-brown-margin-'+digest(plan)[:20],'analysis_only',WHY,parent)
    save(OUT/'registration.json',reg);shutil.copyfile(ENTRY,OUT/'test.py');print('Registered',reg['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='analyse':
        from unaided_pear_margin_score import analyse
        analyse()
    else:{'history':history,'freeze':freeze}[sys.argv[1]](sys.argv[2])
