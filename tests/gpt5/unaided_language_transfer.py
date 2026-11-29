"""Freeze a cross-language, cross-frame, leave-family-out readout on archived fields."""
from pathlib import Path
from urllib.parse import urlencode
import shutil
import sys

from unaided_yellow_calibration import PARENT, ROOT, Client, checked_dir, digest, file_sha, lines, read, save, validate_plan, write_lines

OUT=PARENT.parents[1]/'unaided_native_language_transfer_v1'
ENTRY=Path(__file__).resolve()
SCORE=ENTRY.with_name('unaided_language_transfer_score.py')
METHOD='unaided-transfer-answers-language-family-native.v1'
WHY='留出整个物名家族、句式和指定作答语言，从相反作答语言的原场预测人类典型色，逐题对照模型实际答词。另核验既有食品粉末物对所缺的身份和部位依据。'
RULE=dict(
    scope='Reuse all 53 exposed discovery families and all 424 cases of 3201, no new forward, no old lockbox, no intervention. Unit of replication is noun family. Primary target is published CoDa modal hue, before generation; an answer-target agreement is separately scored only for exact valid answers (including a separate count where they disagree with human reference). An apparent signal may reflect retrieval, planning, category cues or reference error. No inference of storage.',
    fit='Fix B39 after at four parent sites. Each test family, frame, ask-language and answer-language: keep ask language fixed, train on opposite frame and opposite answer language of every other family, one observation per family. Center on training set, normalize, dual ridge lambda=1 plus training-label mean. Scores for 11 colours, missing training classes retained. Same-answer-language cross-frame comparator on same folds. No selection by model success. B20 before/write/after secondary. Also evaluate heldout noun and static span/last embedding, frequency, training-only category prior, top-5 spelling trigram neighbors, and within-condition mismatched noun control (permuted test identities after cross-fit; diagnostic only).',
    primary='At B39 for each of three post-name positions compute human-reference margin = correct class score minus mean of other ten. Average equally over families, frames and question languages within each transfer direction; primary statistic is the weaker of the two transfer directions, across comparisons to B39 noun and five simple baselines. Correct three sites with max statistic over 3999 permutations of modal labels of whole families (+1, seed 3203), refitting all linear operators for train labels. Require minimum margin gain >=0.02 and adjusted p<=.05. Report per-direction/per-frame/per-question hits, ties, margins, descriptive baseline results and exactly matched vs permuted-noun accuracy. Same-language transfer gap is descriptive, never a test of absolute language invariance.',
    validation='Bitwise check matched-input prefixes and values at noun and colour-word sites across answer languages, same trained mappings for prefix comparison. Except for single language token all input ids must match. Independently recompute primary predictions for each of eight cells and every held family at the final position by direct centered feature-space solve. Precomputed control operators have zero diagonal and rows summing to one. No model answer tokens as inputs. Conditional on wrong valid answers, report whether predicted colour matches human, actual answer, or neither. Preserve failed 3201 behavior threshold.',
    material='For the registered baking soda and cocoa powder gap, keep wording and aliases linked to independent authoritative identity and appearance evidence, document aliases already exposed or not cleared without opening locked question texts. Identity, state, exposed family and direct human-judgement evidence required. Never use a botanical or chemical reference to impersonate an independent human rating of a word. Short of 24 independent pairs means no prospective confirmation.')

def history(token):
    checked_dir(OUT,400*2**20,operation='跨作答语言的无档案原场预测')
    c=Client(token_file=token);queries=[]
    for k,v in [('method',METHOD),('q','跨作答语言'),('q','物名异名'),('q','cocoa'),('q','baking soda'),('q','无档案'),('q','跨句式读出')]:
        s=c.request('/runs?'+urlencode({k:v,'limit':30}))
        queries.append(dict(term=v,total=s['total'],runs=[(r['id'],r['plan']['title']) for r in s['items']]))
    parents={}
    for d,names in [(PARENT,['native.json','case_results.jsonl','questions.jsonl','protocol.json','conclusion.json','view-check.json','物品原值-3D.html',*read(PARENT/'native.json')['files']]),
                    (OUT.parent/'unaided_colour_position_transfer_v1',['conclusion.json']), (OUT.parent/'unaided_yellow_calibration_v1',['conclusion.json']),
                    (PARENT.parent/'run-5_anqrqw',['alias-pairs.json','conclusion.json'])]:
        ack=read(d/'closeout.json');sr=c.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert sr['readback_verified'] and not sr['missing_core_roles'] and sr['receipt_sha256']==ack['receipt']
        hashes={f['name']:f['sha256'] for f in sr['artifacts']}
        assert all(file_sha(d/n)==hashes[n] for n in names)
        parents[ack['run']]=dict(receipt=ack['receipt'],files={n:hashes[n] for n in names})
    save(OUT/'history.json',dict(queries=queries,parents=parents,parent=read(PARENT/'closeout.json')['run'],increment=WHY))
    print([(r['term'],r['total']) for r in queries],flush=True)

def freeze(token):
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0
    prior=read(PARENT/'protocol.json');shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    deps={p.name:file_sha(p) for p in (SCORE,ENTRY,ENTRY.with_name('unaided_position_score.py'),ENTRY.with_name('unaided_colour_score.py'))}
    selection=dict(rules=RULE,dependencies=deps,history=file_sha(OUT/'history.json'),material=file_sha(OUT/'material.json'))
    p=prior|dict(title='无档案物体典型色能否跨作答语言与句式从同一位置读出',objective=WHY,principle=RULE['fit'],
      hypothesis='指定另一种作答语言后，提问后的原生状态仍支持跨物名预测典型色。',criteria=RULE['primary'],
      alternatives=RULE['scope'],execution_args=['analyse'],entrypoint_sha256=file_sha(ENTRY),
      analysis=prior['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest(RULE),
      selection=selection,required_artifact_roles=['questions','results','evidence','case_results']))
    validate_plan(p);save(OUT/'protocol.json',p);c=Client(token_file=token);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert any(r['run_id']==h['parent'] and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
    assert all('same_analysis_key' not in r['reasons'] for r in pf['matches'])
    reg=c.start(pf,'unaided-cross-language-'+digest(p)[:18],'analysis_only',WHY,h['parent']);save(OUT/'registration.json',reg)
    shutil.copyfile(ENTRY,OUT/'test.py');print(reg['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        from unaided_language_transfer_score import analyse
        analyse()
