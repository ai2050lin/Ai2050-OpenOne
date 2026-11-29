"""Pre-register genuine branch-specific rollouts after a naturally generated colon."""
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlencode
import argparse,shutil
from colon_reread import D as PARENT,ROOT,Client,read,rows,write_rows,save,digest,file_sha,checked_dir,validate_plan,runtime_identity,order
D=PARENT.parent/'colon_continuation_v1'
METHOD='unaided-colon-reread-continuation.v1'
TITLE='冒号处限制物名读取后模型何时才报出颜色'
WHY='复用自然冒号后三种真实旧词表，在各自受扰的原生键值缓存上继续自然贪心生成，区分提早出现的标点、延迟报原色以及明确改色。'
ARMS=('native','noun','rotated')
LIMIT=40
RULE=dict(
 material='Use all Phase 3559 cases whose verified normal second token was a basic colour, without selecting on any perturbation endpoint, real colour or ensuing response. Preserve both previous splits and list exclusions. Historical exposed families. Unit one noun sense/hypernym family.',
 generate='Old BF16 CUDA 12x64 prefix (real generated colon 25). Native, noun mask and rotation at the colon over B0..39 exactly as before, plus actual restoration for validation. Cache genuinely different per-arm colon KV and exact shared earlier positions, then unmodified model with own new K/V and own greedy IDs. Max 40 generated tokens AFTER colon, including actual historical second token, retain EOS and raw original strings. Fixed incremental shape 12x1, no dedup by visible text. Track each step winner, runner, logits, position and ties.',
 calibration='4 discovery cases selected by frozen hash. Require bitwise normal/noun/rotated/restored second-step full vocabulary and actual noun/rotation displacement and layer norms versus old data; all earlier visible K/V and all native/restored prefix K/V identical. Require independently composed third-step full vocabulary from current per-layer prefix vs persisted cached-step implementation to be bitwise identical across all 3 arms in pilot. Native EOS/padding and origin positions checked. Pilot first 4 tokens including actual seconds, repeat same steps on main and require exact. If calibration fails stop affected main and record why. For main require common denominator cases calibrated, >=80% and >=24 families per split for inference.',
 scoring='Freeze colon_continuation_score.py on fabricated parser unit examples before acquisition. First clearly asserted basic colour in the first substantive complete answer clause; skip leading standalone whitespace/punctuation, simple Answer: prefix. Keep ambiguity, question, negation, list, multi-colour, correction, nonbasic colour, no answer, and open/truncated clause separate. Later explicit self-correction makes ambiguous; do not borrow colours from later examples or new questions. EOS separately from early closed clause. Score delay by generated token of first explicit affirmative basic colour, count from immediately after colon. Do not interpret implicit real-object correctness.',
 outcome='Primary matched panel preselected only on native immediate colour; compare each arm against native first clear affirmative report, conditional second-token whitespace/punctuation slice separately. For paired noun vs rotation compare change in announced colour relative to natural immediate basic colour, including unresolved and native-clause uncertainty in finite-panel bounds, simultaneous family-bootstrap intervals across two splits (50k, seed 3255). Positive directional claim only if conservative familywise 99% lower bound >0 on both splits plus valid N. Report delays and strictly changed answers, same and unresolved, no output-based resampling or post-hoc scorer edits.',
 budget='3 GiB scratch, disk policy at each batch, fixed 40 tokens after colon. GPU serial. Track time and shared/dedicated VRAM every <=5 min. Up to 50 min for main, stage checkpoint if interrupted, no GPU concurrency.'
)

def search(token):
    checked_dir(D,3*2**30,operation=TITLE);c=Client(token_file=token);queries=[]
    for f,t in [('method',METHOD)]+[('q',s) for s in ('冒号续文','冒号位置','推迟报色','报色时机','改变第二词','自然续答','首步改变 B39')]:
        h=c.request('/runs?'+urlencode({f:t,'limit':100}));queries.append(dict(field=f,term=t,total=h['total'],items=[(x['id'],x['plan']['title']) for x in h['items']]))
    parents={}
    for folder in (PARENT,D.parent/'colon_attainability_v1',D.parent/'b39_colour_continuation_v1'):
        cl=read(folder/'closeout.json');rc=c.request('/runs/'+cl['run']+'/receipt?verify=true')
        assert rc['receipt_sha256']==cl['receipt'] and not rc['missing_core_roles'] and rc['readback_verified']
        sha={v['name']:v['sha256'] for v in rc['artifacts']}
        required=['protocol.json','case_results.jsonl','questions.jsonl','capture.json']
        if folder==PARENT:required+=['reference-runtime.zip',*read(folder/'capture.json')['files']]
        for n in required:assert file_sha(folder/n)==sha[n]
        parents[folder.name]=dict(run=cl['run'],receipt=cl['receipt'],hashes=sha)
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,parents=parents,old=read(D.parent/'colon_attainability_v1/next-history.json'),new_validation=WHY))
    print([(v['term'],v['total']) for v in queries])

def freeze(token):
    if (D/'registration.json').is_file():return print(read(D/'registration.json')['id'])
    from colon_continuation_score import check_parser
    check_parser()
    h=read(D/'history.json');assert not h['queries'][0]['total']
    raw=rows(PARENT/'questions.jsonl');prior={r['case_id']:r for r in rows(PARENT/'case_results.jsonl')};qq=[];excluded=[]
    for q in raw:
        r=prior[q['case_id']]
        if not r['eligible'] or r['metrics']['native']['actual_class'] in ('other','punct'):
            excluded.append(dict(case_id=q['case_id'],split=q['split'],reason='正常第二词未立即输出基本色或原门未过'));continue
        qq.append(dict(q,parent_index={k:r[k] for k in ('row','fields','vocab')},native_colour=r['metrics']['native']['actual_class']))
    assert len(qq)==len({q['family'] for q in qq})
    pilot=[r['case_id'] for r in sorted((q for q in qq if q['split']=='discovery'),key=lambda q:order('cont3255/'+q['case_id']))[:4]]
    write_rows(D/'questions.jsonl',qq);save(D/'frame.json',dict(pilot=pilot,excluded=excluded,selected=len(qq),rule=RULE))
    names=('colon_continuation.py','colon_continuation_native.py','colon_continuation_score.py','colon_reread_native.py','b29_cache_native.py','b39_continuation_score.py','unaided_colour_answer_parser.py')
    ds={n:file_sha(Path(__file__).with_name(n)) for n in names};entry=file_sha(Path(__file__));qh=file_sha(D/'questions.jsonl');p=read(PARENT/'protocol.json')
    plan=p|dict(title=TITLE,objective=WHY,hypothesis='保留各自真实计算历史后，部分舍弃立即报色的操作会推迟报原色，部分可导致明确改色。',principle=RULE['generate'],alternatives='标点先验、类别本身含糊、续文截断或多色列举。',criteria=RULE['calibration']+RULE['outcome'],entrypoint_sha256=entry,execution_args=['run'],family_ids=p['family_ids'],
        dataset=p['dataset']|dict(id=METHOD,case_count=len(qq),questions_file_sha256=qh,content_sha256=qh,exposure=RULE['material'],split_manifest_sha256=file_sha(D/'frame.json')),
        acquisition=p['acquisition']|dict(code_sha256=digest(ds),entrypoint_sha256=entry,questions_file_sha256=qh,inputs_sha256=digest([r['input_ids']+[25] for r in qq]),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['run'],shape=[12,64],decode=[12,1],max_new_tokens=LIMIT+1,greedy=True),capture=p['acquisition']['capture']|dict(boundary=RULE['generate'])),
        analysis=p['analysis']|dict(method_version=METHOD,selection=RULE|dict(versions=ds),scoring_sha256=ds['colon_continuation_score.py'],code_sha256=digest(ds)))
    validate_plan(plan);save(D/'protocol.json',plan);c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    assert not any('same_analysis_key' in v['reasons'] for v in pf['matches'])
    reg=c.start(pf,'colon-cont-'+digest(plan)[:18],'new_acquisition',WHY);save(D/'registration.json',reg);shutil.copyfile(Path(__file__),D/'test.py');print(reg['id'],len(qq),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('search','freeze','run'));p.add_argument('--token-file');a=p.parse_args()
    if a.stage=='run':
        from colon_continuation_native import run
        run()
    else:{'search':search,'freeze':freeze}[a.stage](a.token_file)
