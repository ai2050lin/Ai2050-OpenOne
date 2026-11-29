"""Frozen same-amplitude comparison between noun and preceding frame token sources."""
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
import argparse
import shutil
import numpy as np
from colon_reread import D as PARENT, ROOT, Client, read, rows, save, write_rows, file_sha, digest, checked_dir, validate_plan, runtime_identity, order

D = PARENT.parent / 'colon_source_dose_v1'
METHOD = 'unaided-colon-source-dose-matched.v1'
TITLE = '自然冒号处等幅改变物名和相邻句式来源的写入'
WHY = '沿用已发表的分歧色对和物名、前文两条真实来源，在每一道题的每一层为两种方向施加相同且不超出自然幅度的剂量，再比较它们对事前同物色的影响。'
ARMS = ('native','noun','context','rotated','restore')
RULE = dict(
    material='Reuse all 87 discovery and 85 historical holdout families from the previous disagreement panel, same exact prompts and colour contrast, noun and equal-length immediately preceding span. No new lockbox. Select by technical validity only. Colour and real objects are not in prompt. Same query, unequal source-to-query distance.',
    intervention='Only intervene at colon 25 at B0..39 after attention residual before MLP. In current arm pre-edit state compute difference between ordinary and source-masked native attention residual. Common target tau=.50*min(parent noun, parent context L2) per case per layer, fixed before testing. Move toward the actual masked write; cap scale at one, no amplification beyond native masking. Rotation of noun direction at its own current state is matched to same tau. Restore by applying actual candidate edit and returning original native post-attention residual. Report direction cosine; equal amplitude measures a source-derived partial intervention.',
    measure='Save all 5120 delivered coordinates for noun, context and rotation, full natural context-derived direction on its current trajectory, current natural L2 and alignment, exact complete BF16 vocabulary for each arm; use earlier full-mask noun/context and rotation reference vocabularies and first 25 from verified parent. Check same case natural vocab bitwise plus pilot rerun exact. Earlier visible tokens must match. Raw restoration must match each layer and entire vocab. Pairwise actual norm relative discrepancy <=10% at each layer for tau>=.01, each vs target <=10%; below .01 absolute tolerance .01. Cumulative norms match target within 10%; directions with tau>=.01 require cosine >=.95 for all three arms. At least 24 layers with tau>=.05, total target L2 >=1. No zeroing mismatched coordinates to pass.',
    gate='Four independent-of-selection discovery pilot cases first, all technical and dose tests must pass, otherwise stop main, preserve cases, abstain on science. Stop if parent receipts fail. At least 80% and 24 families per panel for inference. Families equal weight. Select no layers or colours after results.',
    outcome='Let M=LSE(frozen identity colour A)-LSE(frozen matched rival B). Predict E=M_context-M_noun>0, R=M_native-M_noun>0 in both panels. Require simultaneous familywise 99% two-sided intervals positive for both quantities and both splits (50000 resamples seed 3253 Bonferroni), plus median E positive and majority positive in both. For dose efficacy require a nontrivial achieved shift: on each panel median abs(native-noun margin) or median abs(native-context margin)>=.10 logits. Separately show M_native-M_context and M_rotated-M_noun, KL, word IDs, noncolour and punctuation, ties, counterexamples. No dose tuning, change of thresholds, extrapolation to long term memory or requirement that a threshold failure means zero effect.'
)

def search(token):
    checked_dir(D, 3*2**30, operation=TITLE)
    client=Client(token_file=token)
    queries=[]
    for field,term in [('method',METHOD)]+[('q',v) for v in ('自然冒号','冒号位置','物名回读','相邻句式','来源方向','同位等幅')]:
        response=client.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=response['total'],items=[(x['id'],x['plan']['title']) for x in response['items']]))
    parent=read(PARENT/'closeout.json')
    receipt=client.request('/runs/'+parent['run']+'/receipt?verify=true')
    assert receipt['readback_verified'] and parent['receipt']==receipt['receipt_sha256'] and not receipt['missing_core_roles']
    hashes={a['name']:a['sha256'] for a in receipt['artifacts']}
    for n in ('case_results.jsonl','questions.jsonl','capture.json','protocol.json','next-history.json','reference-runtime.zip',*read(PARENT/'capture.json')['files']):
        assert file_sha(PARENT/n)==hashes[n]
    save(D/'history.json',dict(old=read(PARENT/'next-history.json'),utc=datetime.now(timezone.utc).isoformat(),queries=queries,parent=parent['run'],receipt=parent['receipt'],hashes=hashes,added=WHY))
    print([(x['term'],x['total']) for x in queries],flush=True)

def freeze(token):
    if (D/'registration.json').is_file():return print(read(D/'registration.json')['id'])
    h=read(D/'history.json');assert h['queries'][0]['total']==0
    measured={r['case_id']:r for r in rows(PARENT/'case_results.jsonl')}
    qq=rows(PARENT/'questions.jsonl')
    for q in qq:
        r=measured[q['case_id']];assert r['eligible'] and q['first_verified'] and q['first']==25
        dose=np.array(r['doses']);q['tau']=(.5*np.minimum(dose[:,0],dose[:,2])).tolist()
        q['parent_index']={k:r[k] for k in ('vocab','fields','row')}
    pilot=[q['case_id'] for q in sorted((q for q in qq if q['split']=='discovery'),key=lambda q:order('dose3253/'+q['case_id']))[:4]]
    write_rows(D/'questions.jsonl',qq);save(D/'frame.json',dict(pilot=pilot,selected=len(qq),rules=RULE))
    names=('colon_source_dose.py','colon_source_native.py','colon_reread_native.py','b29_cache_native.py','neutral_colon_score.py','real_object_color_atlas.py')
    ds={n:file_sha(Path(__file__).with_name(n)) for n in names}
    p=read(PARENT/'protocol.json');qh=file_sha(D/'questions.jsonl');entry=file_sha(Path(__file__))
    plan=p|dict(title=TITLE,objective=WHY,hypothesis='等幅减少来自物名的写入，相比相邻来源会更多降低两色分差。',principle=RULE['intervention'],alternatives='格式与词位、自然剂量、其他前缀路径可能解释效应。',criteria=RULE['gate']+RULE['outcome'],entrypoint_sha256=entry,execution_args=['run'],
        dataset=p['dataset']|dict(id=METHOD,content_sha256=qh,questions_file_sha256=qh,split_manifest_sha256=file_sha(D/'frame.json'),exposure=RULE['material']),
        acquisition=p['acquisition']|dict(code_sha256=digest(ds),entrypoint_sha256=entry,questions_file_sha256=qh,environment_sha256=digest(runtime_identity()),capture=p['acquisition']['capture']|dict(boundary=RULE['measure'])),
        analysis=p['analysis']|dict(method_version=METHOD,selection=RULE|dict(versions=ds,parent=h['receipt']),scoring_sha256=digest(RULE['outcome']),code_sha256=digest(ds)))
    validate_plan(plan);save(D/'protocol.json',plan);c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'colon-dose-'+digest(plan)[:18],'new_acquisition',WHY);save(D/'registration.json',reg);shutil.copyfile(Path(__file__),D/'test.py')
    print(reg['id'],len(qq),pilot,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['search','freeze','run']);parser.add_argument('--token-file');a=parser.parse_args()
    if a.stage=='run':
        from colon_source_native import run
        run()
    else:{'search':search,'freeze':freeze}[a.stage](a.token_file)
