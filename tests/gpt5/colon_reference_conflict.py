"""Register a new score on archived natural-colon interventions and human typicality surveys."""
import argparse,shutil
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlencode
from colon_reread import D as SOURCE,ROOT,Client,read,rows,save,write_rows,digest,file_sha,checked_dir,validate_plan,COLORS
from within_class_colour import OUT as WORDNET,WN_SHA
D=SOURCE.parent/'colon_reference_conflict_v1'
CONT=SOURCE.parent/'colon_continuation_v1';TYP=SOURCE.parent/'typical_photo_conflict_v1'
EARLY=SOURCE.parent/'neutral_colon_second_v1';CROSS=SOURCE.parent/'colon_cache_cross_v1'
METHOD='unaided-colon-reference-conflict.v1'
TITLE='物名回读会加强与人类典型色相反的原答吗'
WHY='在已有原生物名阻断与等幅旋转上，首次用本题实际肯定报出的色对同一物义的人类典型色计分，分开名称、实物参照、自由原答与同题干预。'
RULE=dict(
 material='All 172 colon reread questions, one per immediate hypernym family, exactly the old 87/85 exposed groups. Use the 3562 archived unmodified first substantive closed affirmative clause (including its original parser flags). A is that clause colour only when equal to the actual immediate native basic colour. The 63 without continuation, ambiguous or question/multicolour cases cannot supply A. Do not use treated or alternate-prompt predictions to identify A. No GPU, no new prompt, no sealed cases, no pooled photo surveys.',
 reference='Exact normalized English name in previously sealed 3534 human materials; use its preexisting whole-object generic thresholded human_mode and raw respondents or source rows, with no conflicting strong generic hue. CoDa >=.70 and lead >=.20; MemoryColors documented >=8/11; Tanaka/Nagai >=70% agreement; Kim sighted modal share >=.75 and >=12 responses on original criterion. Preserve weak, nongeneric or nonbasic references separately. Only count independent survey sources once. Do not upgrade photographs, alternate prompt, output prior or an indirect colour name. Bind object identity by same CoDa ID in question when available, otherwise require exact WordNet noun lemma at archived sense and single noun sense in WordNet for unqualified prompt. Explicit part/state qualifier in humans is excluded; colour-bearing names excluded as in parent. Retain generous upper bound across all matching word forms despite sense uncertainty, compare separate fully clear references and answers. Do not treat missing references as disagreements. Scope is a typicality norm, not individual physical ground truth.',
 sealing='With registered rules, link only external records and native archived clause data. Seal case-family, A/R (including missing), source identities, scope and all inclusion/exclusion reasons with exact digests before opening noun/rotated logits. Historic material was exposed earlier, this is a new analysis of old data. Treatment outcomes not used for eligibility. If fewer than 18 families possible, show exact intersection, missing causes and descriptive individual admissible contrasts only. No inferential conclusion from a smaller available subset.',
 measure='On each genuine A != R, using the unchanged 3559 colour-token groups, M=logsumexp(z[A])-logsumexp(z[R]); compute raw M_native-M_noun and E=M_rotated-M_noun. E>0 favours amplification of the model-reported A relative to R over an equal-dose direction change; negative favours relative R. Rebuild original BF16 vocabulary and exact native/restore identity from XOR shards. Verify actual natural second ID, scores, dose and per-family splitting. Numerical equality E=0 remains a tie. No alternate competitor, no new grouping, no pooling of individual word forms across families.',
 gate='Use each original split separately, plus combined descriptive count. Infer only with >=18 independent nonzero discordant families in each split, original verified calibration/dose/restoration, and two agreeing directions. Use two-sided exact sign test with Holm across the two splits (familywise .05), equal-family paired 99% simultaneous percentile CIs for mean E (50k resamples, seed 3257; tails .0025,.9975), and raw sign reported. Positive/negative only if sign evidence, both mean CIs and raw mean share sign. Also give pooled possible-family upper bound against the historical absolute minimum of 18; prior 24 new near-class object pairs needed for parameter-memory claim remains separate. No threshold adjustment. Storage estimate 256 MiB, no disk-C or new forward.')
def history(token):
    checked_dir(D,256*2**20,operation=TITLE);c=Client(token_file=token);qs=[]
    for f,t in [('method',METHOD)]+[('q',s) for s in ('冒号位置','同物预测的颜色','典型色与跨图','资料参照','物名回读','分歧家族','人类典型色','模型实际答词')]:
        h=c.request('/runs?'+urlencode({f:t,'limit':100}));qs.append(dict(field=f,term=t,total=h['total'],items=[(v['id'],v['plan']['title']) for v in h['items']]))
    parents={}
    for folder,required in [(SOURCE,['protocol.json','capture.json','questions.jsonl','case_results.jsonl']),
        (CONT,['case_results.jsonl','protocol.json','questions.jsonl']), (TYP,['materials.jsonl','material-seal.json','protocol.json','scope-review.json']),
        (EARLY,['questions.jsonl','wordnet-license.txt']), (CROSS,['next-history.json','conclusion.json'])]:
        cl=read(folder/'closeout.json');r=c.request('/runs/'+cl['run']+'/receipt?verify=true')
        assert r['readback_verified'] and not r['missing_core_roles'] and r['receipt_sha256']==cl['receipt']
        hs={v['name']:v['sha256'] for v in r['artifacts']}
        if folder==SOURCE:required += [n for n in read(folder/'capture.json')['files'] if n.startswith('main-vocab')]
        for n in required:assert file_sha(folder/n)==hs[n]
        parents[folder.name]=dict(run=cl['run'],receipt=cl['receipt'],hashes=hs)
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=qs,parents=parents,previous=read(CROSS/'next-history.json'),new_validation=WHY))
    print([(q['term'],q['total']) for q in qs])
def freeze(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    h=read(D/'history.json');assert not h['queries'][0]['total'];p=read(SOURCE/'protocol.json')
    shutil.copyfile(SOURCE/'questions.jsonl',D/'questions.jsonl')
    assert file_sha(D/'questions.jsonl')==p['dataset']['questions_file_sha256'] and file_sha(WORDNET/'wordnet.zip')==WN_SHA
    v={s:file_sha(Path(__file__).with_name(s)) for s in ('colon_reference_conflict.py','colon_reference_evidence.py','within_class_colour.py')}
    sel=RULE|dict(code=v,wordnet=WN_SHA,parents={k:d['receipt'] for k,d in h['parents'].items()})
    plan=p|dict(title=TITLE,objective=WHY,principle=RULE['measure'],criteria=RULE['gate'],hypothesis='自动提取的物名关联在模型原答与可信典型色相反时仍可偏向原答。',alternatives='人类证据针对另一物义、部位或状态，模型仅在候选中列色，扰动只造成格式变化。',entrypoint_sha256=v['colon_reference_conflict.py'],execution_args=['run'],analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(v),scoring_sha256=v['colon_reference_evidence.py'],selection=sel))
    validate_plan(plan);save(D/'protocol.json',plan);c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    rid=h['parents'][SOURCE.name]['run'];assert any(m['run_id']==rid and 'same_acquisition_key' in m['reasons'] for m in pf['matches'])
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=c.start(pf,'colon-ref-'+digest(plan)[:18],'analysis_only',WHY,rid);save(D/'registration.json',reg);shutil.copyfile(Path(__file__),D/'test.py');print(reg['id'])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('search','freeze','run'));ap.add_argument('--token-file');a=ap.parse_args()
    if a.stage=='run':
        from colon_reference_evidence import seal,evaluate
        seal();evaluate()
    else:{'search':history,'freeze':freeze}[a.stage](a.token_file)
