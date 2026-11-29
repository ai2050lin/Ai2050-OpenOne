"""Register a comparison of genus matching and blind pre-write donor matching."""
from pathlib import Path
from urllib.parse import urlencode
import shutil
import sys
from flower_missing_corner import OUT as CORNER, PARENT, PRIOR
from colour_unit_community import BASE,Client,checked_dir,digest,file_sha,read,save,validate_plan

OUT=BASE/'flower_prewrite_donor_v1'
TITLE='按答前词表竞争状态选择另一物种能否胜过按属名选择'
WHY='从固定四格的三个非目标物种中按目标写前词表选供体，先测这种选择与同属选择实际分歧多少，再评分；此前固定属名、种加词或加法均未用目标写前分布选择供体。'
METHOD='qwen14b-flower-prewrite-js-donor.v1'
CAND=('genus','epithet','neither')
ARMS=('nearest','farthest','genus','uniform','same','pre')
DEPS=('flower_donor_measure.py','flower_donor_score.py','flower_corner_measure.py','colour_net_token_score.py')
RULE=dict(material='Pinned 24 confirm quartets, 4 distinct species and four target wordings F3..6=384 endpoints; earlier exposed same flowers (no new lockbox). 192 F1,F2 donor endpoints (available old runs), original 24 discovery families only for frozen frame correction. No full model forward or generation. No target old write, other species current frame write, target y, reference colour, final word, or matching on any final answer in donor choice. Metadata defines three legal other taxa and independent genus baseline.',
 select='For each target and donor frame compute same-snapshot BF16 final RMSNorm/lm_head on measured B39 pre-MLP residual h in CUDA groups of eight, all 151936 logits. P=FP64 softmax(target). Q_d=(softmax(h_d1)+softmax(h_d2))/2 (average probabilities). Use natural-log sqrt(Jensen-Shannon divergence) where JS=.5 KL(P||M)+.5 KL(Q||M), M=(P+Q)/2. Choose argmin/argmax distances; exact ties resolved by SHA256(target ID plus candidate first case ID). Save all distances, deterministic order, tied candidates, gap with second, and flag gap<=0.001 in sqrt-nats (descriptive only). Exact tie separate from near-tie. Store lossless BF16 prewrite logits for the 576 relevant open endpoints with row identity, compressed by chunks to support independent recomputation. Selection file on disk before using donor y. Native readout gate: 384 pre-write deterministic tops plus ties and native-token ranks must reproduce 3239 pre; each target original-y replay already calibrated plus inherited reference hashes for all 384; source/score loading only after selection+forecasts saved.',
 forecast='Transfer donor mean u=y-h from F1,F2 plus same frozen discovery frame correction; add known h and convert to BF16. Rank-blind selection never reads right answer. Compare closest, farthest, same-genus uses one donor each, with equal-weight mean of all three writes and privileged same-species scored separately. Keep simple pre baseline. Freeze vectors for nearest/farthest/genus/uniform before score access. Same-species reference strictly postfreeze. Reuse signed non-averaged native donor arms if bit-identical with 3239. Report posthoc best attainable single-donor KL among the three, chosen hindsight using target distribution only after scoring, no prediction claim. Uniform is the average write then project, distinct from expectation of random-choice loss.',
 gate='On all 384 and additionally restricted to nearest != genus, require at least 48 discordant endpoints, >=16 independent discordant families and >=8 discordant families in EACH of four frames for a discriminating claim. For superiority nearest vs genus on both panels, each family equal, >=5% relative lower mean KL and >=5% lower write RMSE tested separately; whole-family paired bootstrap lower >0 (10000,seed3241,one-sided .025 for two panels) and positive in all four frames on both. Accuracy same lower and frame signs, any positive effect. Voracious selection on unchanged ties excluded as extra evidence: report exact/near ties and robust discordances with gap>0.001, honor original definition. Insufficient gate is underpowered, not evidence of equivalence. Closest vs farthest/uniform descriptive. Own-taxon comparison separately equivalence called only when paired 95% CI of ratio of family means and four frame ratios in [.95,1.05] for KL/RMSE, [−.02,+.02] for top1 differences. Retain all counterexamples, unique pre/post flips (>=8 families/frame for subgroup inference), tied winners/external reference mismatch, strict 4 pairs/1 family, physical 0/24.',
 resources='Single CUDA readout only, <=3 GiB allocated, disk peak <=1 GiB, native values and donor IDs visible in offline 3D; keep prior reference semantics, local/center source hashes, sample progress every <5 min including process GPU counters if available. CPU KL in vocab chunks, family clustering. Do not equate model word confidence with true species information.')
FILES={PARENT:('questions.jsonl','protocol.json','case_results.jsonl','endpoint-scores.jsonl','predictions.npz','native-endpoints.npz','lookup.json','readout.json',*(f'new-reference-{i:02d}.npz' for i in range(6))),PRIOR:('weight-identity.json',*(f'reference-logits-{i:02d}.npz' for i in range(6))),CORNER:('conclusion.json','protocol.json','readout.json')}

def history(token):
    checked_dir(OUT,2**30,operation=TITLE)
    c=Client(token_file=token);queries=[]
    for field,t in [('method',METHOD),*(('q',x) for x in ('供体选择','答前词表','Jensen','JS距离','最近供体','同属','词表竞争','写入前','末层竞争','净写入','四格'))]:
        q=c.request('/runs?'+urlencode({field:t,'limit':100}))
        queries.append(dict(query=t,total=q['total'],hits=[(r['id'],r['plan']['title']) for r in q['items']]))
    parents={}
    for d in FILES:
        b=read(d/'closeout.json');a=c.request('/runs/'+b['run']+'/receipt?verify=true')
        assert a['readback_verified'] and a['receipt_sha256']==b['receipt']
        parents[d.name]=dict(run=b['run'],receipt=b['receipt'],files={r['name']:r['sha256'] for r in a['artifacts']})
    save(OUT/'history.json',dict(queries=queries,parents=parents,increment=WHY));print([(q['query'],q['total']) for q in queries],flush=True)

def freeze(token):
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0
    for d,files in FILES.items():assert all(file_sha(d/n)==h['parents'][d.name]['files'][n] for n in files)
    shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    old=read(PARENT/'protocol.json');code=file_sha(Path(__file__));deps={n:file_sha(Path(__file__).with_name(n)) for n in DEPS}
    p=old|dict(title=TITLE,objective=WHY,hypothesis='写前全词表最近的其他物种能比按同属取供体预报更准确。',alternatives='写前相似只反映表面选词；或最近与同属大多相同；或净写入还有其他变化。',principle=RULE['select']+RULE['forecast'],criteria=RULE['gate'],entrypoint_sha256=code,
      dataset=old['dataset']|dict(id=METHOD,exposure=RULE['material']),analysis=dict(method_version=METHOD,code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),
       selection=dict(rules=RULE,deps=deps,parents={k:v['receipt'] for k,v in h['parents'].items()},history=file_sha(OUT/'history.json')),required_artifact_roles=['questions','case_results','native_field','results']))
    validate_plan(p);save(OUT/'protocol.json',p);c=Client(token_file=token);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    r=c.start(pf,'prewrite-donor-'+digest(p)[:18],'analysis_only',WHY,h['parents'][PARENT.name]['run'])
    save(OUT/'registration.json',r);shutil.copyfile(__file__,OUT/'test.py');print(r['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        p=read(OUT/'protocol.json');assert read(OUT/'registration.json')['id'] and file_sha(Path(__file__))==p['entrypoint_sha256']
        assert all(file_sha(Path(__file__).with_name(n))==v for n,v in p['analysis']['selection']['deps'].items())
        from flower_donor_measure import run
        run(p)
