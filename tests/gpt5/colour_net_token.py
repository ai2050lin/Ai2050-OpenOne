"""Register a held-family, full-vocabulary forecast from measured last-block writes."""
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from colour_write_gain import RAW,PRIOR as GAIN,OUT as PARENT
from colour_unit_community import BASE,Client,checked_dir,digest,file_sha,read,save,validate_plan
from epithet_wording_repeat import ARC,WORK

OUT=BASE/'colour_net_token_v1'
TITLE='借用同一物种对的实测末层写入能否预测下一词分布'
METHOD='qwen14b-held-flower-netwrite-to-vocabulary.v1'
WHY='在原192条比较中，固定右端真实写前状态，用同物对或另一属的两问实测净更新预测全词表分布和改词，连接此前的几何预测与模型实际首词。'
RULE=dict(material='Same 1152 open prompts, parent 3237 BF16 pre-MLP post=h and block output y. Same 192 directed comparisons in 24 confirm families F3..6. No new model forward/generation, no reserved families. Input BF16 full terms converted to double before subtraction; write=u=y-h includes residual rounding. Family-equal. Keep all outputs/errors and unresolved 4/1 strict token matches, and physical memory 0 of 24. This is not a new lockbox.',
 forecast='For target ends L,R, anchor=h_R+u_L. In each donor F1,F2 use within-genus u_right-u_left. Predicted state: anchor + fixed raw 3234 scale times mean of two donor differences (same genus or peer genus). Baselines transfer unchanged left write anchor, and right pre-state h_R. Oracle y_R, and h_R+u_L+u_R-u_L should agree within BF16 exactly. No right answer, y_R, expected colour, right logZ or target-word-conditioned means used in forecast. Save four full BP16/BF16 rounded states plus readout reference. No training. Compare first winning IDs, inclusive top ties, emitted token probability and rank, KL(P_y || P_forecast), top sets. Report actual free output separately; no new continuation. Left/other donor answers are not a predictor input.',
 calibration='Check original material and snapshot hashes, eval RMSNorm in float32 with epsilon then cast to BF16 and learned BF16 gain, true BF16 vocabulary head, CUDA once under lease. Batches of 8, full head projection matches original shape. Blockwise FP64 softmax/KL stats with stable logsumexp. Compare all 1152 y replays against archive first argmax ID, native full-logZ and all 11 colour logsumexp groups from the trusted source; each eligible iff all three match, both numeric tolerances <=1e-4. Whole-panel native-readout gate requires all 192 right targets pass, report left eligibility and all 1152. Failed rows retained and only labelled conditional replay, not an independent native full-vocabulary truth. Ties use smallest native ID for deterministic agreement, also report competition rank and tie multiplicity. Original full vocab logits unavailable unless independently archived at same case. Candidate colour group sums alone do not establish whole-vector equality.',
 gates='Primary KL claim requires >=5% reduction in equal-family mean KL relative to each of peer, anchor and pre, simultaneous one-sided paired family-bootstrap lower >0 (10000 draws seed 3238, alpha=.05/3), and positive improvements over each in all four frames. Separately original-greedy top1 exact claim: beat each comparator in average accuracy with .05/3 family lower>0 and positive in all frames, using original emitted ID, inclusive ties descriptive. Real-change claims: distinguish left->right different native argmax (unique at both), from genuine right pre->post winner changes unique in both. At least 8 independent families per frame for inference in each subgroup; tabulate regardless, along with ties, right/wrong reference, strictly matched parent stratum. Preserve old physical gate. Freeze all states before scoring. Full-distribution vs deterministic top1 vs reality correctness separate. No claim about storage or intervening in the live model.',
 budget='Single local GPU only for normalization/readout of archived states, max 3 GiB CUDA allocated; 8 rows per batch, 16384-token blocks for double-precision probability statistics, native output head reused. Save per-case calibration, all per-edge/state/prediction evidence and hashed vocab replay chunks for held targets; adequate local disk budget 1 GiB, keep original sources. Technical logs show elapsed/ETA and process GPU memory.')
FILES={PARENT:('protocol.json','questions.jsonl','case_results.jsonl','native-endpoints.npz','write-edges.jsonl','lookup.json','conclusion.json'),RAW:('pairs.jsonl','fit.json'),ARC:()}
DEPS=['colour_net_token_readout.py','colour_net_token_score.py']

def history(token):
    checked_dir(OUT,2**30,operation=TITLE)
    c=Client(token_file=token);queries=[]
    for field,s in [('method',METHOD),*(('q',s) for s in ('净写入','下一词分布','写入前','跨问法','同一物种对','原生全词表','末层写入','真实首词','换物种'))]:
        r=c.request('/runs?'+urlencode({field:s,'limit':90}));queries.append(dict(query=s,total=r['total'],hits=[(v['id'],v['plan']['title']) for v in r['items']]))
    old=read(PARENT/'history.json')['parents'];parents={}
    for d in [PARENT,RAW,ARC,BASE/'flower_before_write_v1',BASE/'colour_activation_readout_v1',GAIN]:
        base=old[d.name] if d.name in old else read(d/'closeout.json')
        ack=c.request('/runs/'+base['run']+'/receipt?verify=true');assert ack['readback_verified'] and ack['receipt_sha256']==base['receipt']
        parents[d.name]=dict(run=base['run'],receipt=base['receipt'],files={v['name']:v['sha256'] for v in ack['artifacts']})
    save(OUT/'history.json',dict(queries=queries,parents=parents,increment=WHY))
    print([(v['query'],v['total']) for v in queries],flush=True)

def freeze(token):
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0
    for d,files in FILES.items():assert all(file_sha(d/n)==h['parents'][d.name]['files'][n] for n in files)
    for n in ('protocol.json','case_results.jsonl'):assert file_sha(WORK/n)==h['parents'][ARC.name]['files'][n]
    old=read(PARENT/'protocol.json');shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    code=file_sha(Path(__file__));dep={n:file_sha(Path(__file__).with_name(n)) for n in DEPS}
    p=old|dict(title=TITLE,objective=WHY,hypothesis='同物对净写入的跨问法预测比另外三种固定基线更接近右端实答分布。',alternatives='右端写入前残差已决定大多数首词，或者常见色词和共享种加词已足够。',principle=RULE['forecast'],criteria=RULE['gates'],entrypoint_sha256=code,execution_args=['analyse'],
      dataset=old['dataset']|dict(id=METHOD,exposure=RULE['material']),analysis=dict(method_version=METHOD,code_sha256=digest([code,dep]),scoring_sha256=digest(RULE),
        selection=dict(rules=RULE,deps=dep,parents={k:v['receipt'] for k,v in h['parents'].items()},history=file_sha(OUT/'history.json')),
        required_artifact_roles=['questions','case_results','native_field','results']))
    validate_plan(p);save(OUT/'protocol.json',p);c=Client(token_file=token);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    r=c.start(pf,'net-token-'+digest(p)[:18],'analysis_only',WHY,h['parents'][PARENT.name]['run'])
    save(OUT/'registration.json',r);shutil.copyfile(__file__,OUT/'test.py');print(r['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        p=read(OUT/'protocol.json');assert read(OUT/'registration.json')['id'] and file_sha(Path(__file__))==p['entrypoint_sha256']
        assert all(file_sha(Path(__file__).with_name(n))==v for n,v in p['analysis']['selection']['deps'].items())
        from colour_net_token_readout import run
        run(p)
