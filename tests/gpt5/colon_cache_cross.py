"""Register the third-token factorial intervention on saved native colon K/V and word IDs."""
import argparse, shutil
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlencode
from colon_continuation import D as PARENT,ROOT,ARMS,Client,read,rows,write_rows,save,digest,file_sha,checked_dir,validate_plan,runtime_identity
D=PARENT.parent/'colon_cache_cross_v1'
METHOD='unaided-colon-cache-word-cross.v1'
TITLE='同一可见词下冒号缓存怎样改变第三步选词'
WHY='将每题已有三条真实冒号缓存与三臂实选的第二词逐项交叉，固定一路，只改变另一路，保留每个不同条件的完整第三步词表。'
RULE=dict(
 material='Reuse all 109 Phase 3562 nouns, one per hypernym, original exposed splits 50/59, no outcome filtering. Four existing discovery pilot cases first, original ordering and 12x64 + 12x1 layouts. No new external colour truth or new identities.',
 design='At the natural colon 25, rebuild the normal shared left-padded prefix once per batch. Earlier positions use the same actual normal K/V tensors for every branch. Parent verified earlier-position identity across all three sources. Exact original raw BF16 colon K/V from native, noun mask and same-position matched rotation. Cross each with all distinct real second-word IDs of these same three branches. Cache-index and word-index are independent. Duplicate words per cache/subject are one condition; preserve source identities. Ordinary third-step query, embeddings, MLP, RMS and readout unchanged. No new word samples or 40-token generation.',
 gate='Already exposed parent archive verified. Pilot native colon KV rederived all 40 layers; three supplied KV all bits survive loading. Native no-op live vs cached whole vocabulary exact. All pilot three diagonal 3rd vocabularies bit equal to old independent live arrays and old cached arrays; both deterministic top2 IDs and scores equal. Main same native KV, no-op and every historical diagonal winner/runner exact; original main full vocab missing except four pilots. Same earlier K/V by identity. Same original second-step native full vocabulary replay vs previous run. Only expand off-diagonals following gates. Failed rows remain in denominator accounting. Main pilot raw complete matrices recheck where overlapping. At least 80% and 24 valid per split. Stop main if pilot fails.',
 scoring='Within one family use p00=softmax(normal colon KV, actual normal second ID) and D(c,w)=KL(p00||p(c,w)) in nats from complete BF16 vocab logits converted to float64. For noun and rotation define C=D(c,w0), W=D(0,wc), T=D(c,wc), I=T-C-W. Equal words have exactly zero W and I. This scalar interaction depends on the KL baseline, not a percentage of memory. Primary E=Cnoun-Crot measures source-specific cache strength beyond matched rotation at the exact same natural visible word. Secondary V=Wnoun-Cnoun and Inoun. Compute six simultaneous 99% familywise percentile intervals (50k paired family bootstrap, by split, seed 3256, tails .01/12). Material affirmative superiority requires both split lower bounds >.01 nat plus positive median E and strict majority E>0 for E; for V both lower>.01, interaction signed material only both entirely above +.01 or both below -.01. Otherwise describe actual values and reversals. For every arm record raw distances, margins, top2, full word distribution including ties, real diagonal vs diagnostic crossing. Describe same-word/changed-space/other and next-word A./numeric precursors separately as descriptive slices. No binding-memory claim.',
 budget='Single sequential local Qwen3-14B CUDA BF16; 2 GiB additional disk D, 20 GiB reserve, <=30 min. Partial missing or calibration failure has an explicit row. Main score and archived cached bit patterns retained; full vocab on every distinct measured condition. No future locked sample.')
def history(token):
    checked_dir(D,2*2**30,operation=TITLE);c=Client(token_file=token)
    queries=[]
    for field,term in [('method',METHOD)]+[('q',w) for w in ('冒号缓存','第三词','相同第二词','冒号位置','同一延长前缀','冒号处限制')]:
        h=c.request('/runs?'+urlencode({field:term,'limit':100}));queries.append(dict(field=field,term=term,total=h['total'],items=[(r['id'],r['plan']['title']) for r in h['items']]))
    archives={}
    for folder in (PARENT,PARENT.parent/'colon_reread_v1'):
        cl=read(folder/'closeout.json');rc=c.request('/runs/'+cl['run']+'/receipt?verify=true')
        assert not rc['missing_core_roles'] and rc['readback_verified'] and cl['receipt']==rc['receipt_sha256']
        hashes={a['name']:a['sha256'] for a in rc['artifacts']}
        need=['case_results.jsonl','questions.jsonl','protocol.json','capture.json','reference-runtime.zip']
        if folder==PARENT:need+=['pilot-cases.jsonl','pilot.json','next-history.json']+read(folder/'capture.json')['files']
        else:need+=list({q['parent_index']['vocab'] for q in rows(PARENT/'questions.jsonl')})
        for n in need:assert file_sha(folder/n)==hashes[n]
        archives[folder.name]=dict(run=cl['run'],receipt=cl['receipt'],hashes=hashes)
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,parents=archives,prior=read(PARENT/'next-history.json'),increment=WHY))
    print([(q['term'],q['total']) for q in queries])
def freeze(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    assert not read(D/'history.json')['queries'][0]['total']
    p=read(PARENT/'protocol.json');qq=rows(PARENT/'questions.jsonl')
    write_rows(D/'questions.jsonl',qq)
    versions={n:file_sha(Path(__file__).with_name(n)) for n in ('colon_cache_cross.py','colon_cache_cross_native.py','colon_cache_cross_metrics.py','colon_continuation_native.py','b29_cache_native.py')}
    save(D/'frame.json',dict(cases=[(r['case_id'],r['family'],r['split']) for r in qq],pilot=read(PARENT/'frame.json')['pilot'],rules=RULE,versions=versions))
    sha=file_sha(D/'questions.jsonl');entry=versions['colon_cache_cross.py']
    plan=p|dict(title=TITLE,objective=WHY,hypothesis='同一物名的受扰缓存与可见第二词可独立改变第三步的词表分布，实际贡献可随分支而变。',alternatives='格式词的自回归接续、任意等幅改变、正常词本身已经决定后继。',principle=RULE['design'],criteria=RULE['gate']+' '+RULE['scoring'],entrypoint_sha256=entry,
        dataset=p['dataset']|dict(id=METHOD,exposure=RULE['material'],content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=file_sha(D/'frame.json')),
        acquisition=p['acquisition']|dict(code_sha256=digest(versions),entrypoint_sha256=entry,environment_sha256=digest(runtime_identity()),questions_file_sha256=sha,inputs_sha256=digest([sha,read(PARENT/'closeout.json')['receipt']]),generation=dict(script_args=['run'],shape=[12,64],decode=[12,1],max_new_tokens=3,greedy=True),capture=p['acquisition']['capture']|dict(boundary=RULE['design'])),
        analysis=p['analysis']|dict(method_version=METHOD,selection=RULE|dict(versions=versions),scoring_sha256=versions['colon_cache_cross_metrics.py'],code_sha256=digest(versions)))
    validate_plan(plan);save(D/'protocol.json',plan);c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    assert not any('same_analysis_key' in v['reasons'] for v in pf['matches'])
    reg=c.start(pf,'colon-cross-'+digest(plan)[:18],'new_acquisition',WHY);save(D/'registration.json',reg);shutil.copyfile(Path(__file__),D/'test.py');print(reg['id'],len(qq),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('search','freeze','run'));p.add_argument('--token-file');a=p.parse_args()
    if a.stage=='run':
        from colon_cache_cross_native import run
        run()
    else:{'search':history,'freeze':freeze}[a.stage](a.token_file)
