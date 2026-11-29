"""Register the no-neighbour test on already exposed flower questions."""
from pathlib import Path
from urllib.parse import urlencode
import shutil
import sys
from colour_net_token import OUT as PARENT, PARENT as PREVIOUS, RAW
from colour_unit_community import BASE,Client,checked_dir,digest,file_sha,read,save,validate_plan

OUT=BASE/'species_write_transfer_v1'
TITLE='撤去同题近邻后能否从同一物种的旧问法预报选词'
WHY='取消目标问法另一物种的实测净写入，同时预测四格的两端，按相同供体数分别匹配整个物种、只匹配属、只匹配种加词或都不匹配。'
METHOD='qwen14b-absolute-species-netwrite-vocabulary.v1'
ARMS=('same','genus','epithet','neither','frame','pre')
DEPS=('species_write_measure.py','species_write_metrics.py','colour_net_token_score.py')
RULE=dict(material='Use the 1152 open BF16 endpoints from 3237/3238; 24 discovery quartets times four taxa and six frames. Predict 24 confirm quartets times four taxa and four frames F3..F6, 384 endpoints (24 independent families). Never open reserved records. No new generation. These are exposed samples and include 192 previously assessed right ends. Original colour reference and actual answer restricted to scoring.',
 forecast='h=measured post-attention B39 residual; y=actual final residual; u=y-h computed in float64. In the 24 discovery quartets compute mean u per frame, adjusted by subtracting the equal-weight average of discovery F1 and F2. For a held target in F3..F6 use only h of target and F1,F2 of one donor taxon: mean observed u of donor plus the same discovery frame adjustment. Arms: exact species, same genus other epithet, other genus same epithet, neither shared. Additional baselines h+discovery mean u for target frame, or h alone. Fixed unit gains; no fitted scales. No target-frame other taxon states, target y, target word, target reference or matched answers used by forecasts. Save BF16 forecast states and all donor IDs before target scores accessed.',
 gate='All 384 native y readouts must match archived greedy first ID, native logZ and eleven colour groups to 1e-4 and 192 previously archived reference replay logits must agree bitwise. Primary: mean KL(P_native||P_forecast) must be >=5% lower for same relative to EACH other arm, paired family bootstrap one-sided .05/5 lower >0 AND same direction in each of four target frames. Accuracy separately requires positive gain relative to every arm with same lower bound and frame signs. Net update prediction: before final BF16 rounding report coordinate RMSE per target; same 5% rule compared to all arms with own family test, interpret separately. 10000 joint family draws seed3239; equal weight by family within subgroups. Report actual emitted token probability, rank and deterministic vs inclusive ties; unique pre/post changed, actual correct/wrong vs registered external reference, score failures/opposite examples and 4/1 strict pair context, external 0/24. Change-specific conclusions require >=8 families per frame. For incorrect/unknown references retain verbatim responses; classification based on frozen source scoring. Conditional inference only, no causal or new family-of-species identity claim.',
 budget='Reserve <=1 GiB disk, <3 GiB GPU allocation. Isolated local CUDA only for batch-eight final norm and readout on frozen BF16 inputs. Reuse native endpoints and previously saved bitwise reference logits, including their missing historical per-vocabulary boundary. Current and original full inputs and calibration are traceable. Save newly reconstructed reference logits for the other 192 only. Point plots of all 5120 coordinates with native and forecast values, archived full answer, tested donor and empty states.')
FILES={PARENT:('protocol.json','native-endpoints.npz','case_results.jsonl','questions.jsonl','lookup.json','weight-identity.json','conclusion.json',*(f'reference-logits-{n:02d}.npz' for n in range(6))),PREVIOUS:('native-endpoints.npz',),RAW:('pairs.jsonl',)}

def history(token):
    checked_dir(OUT,1024**3,operation=TITLE)
    c=Client(token_file=token)
    queries=[]
    for field,t in [('method',METHOD),*(('q',x) for x in ['同一物种','种加词','属名','同一问法','绝对写入','近邻','净写入','下一词分布','异属','末层写入'])]:
        q=c.request('/runs?'+urlencode({field:t,'limit':100}))
        queries.append(dict(query=t,total=q['total'],hits=[(x['id'],x['plan']['title']) for x in q['items']]))
    parents={}
    for d in FILES:
        base=read(d/'closeout.json')
        ack=c.request('/runs/'+base['run']+'/receipt?verify=true')
        assert ack['readback_verified'] and ack['receipt_sha256']==base['receipt']
        parents[d.name]=dict(run=base['run'],receipt=base['receipt'],files={x['name']:x['sha256'] for x in ack['artifacts']})
    save(OUT/'history.json',dict(queries=queries,parents=parents,increment=WHY))
    print([(q['query'],q['total']) for q in queries],flush=True)

def freeze(token):
    hist=read(OUT/'history.json')
    assert hist['queries'][0]['total']==0
    for d,ns in FILES.items():
        assert all(file_sha(d/n)==hist['parents'][d.name]['files'][n] for n in ns)
    assert file_sha(PARENT/'native-endpoints.npz')==file_sha(PREVIOUS/'native-endpoints.npz')
    old=read(PARENT/'protocol.json')
    shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    code=file_sha(Path(__file__))
    deps={n:file_sha(Path(__file__).with_name(n)) for n in DEPS}
    p=old|dict(title=TITLE,objective=WHY,hypothesis='撤去同题近类的写入后，匹配完整物种仍可比五种冻结对照更准确预测末层更新和输出。',alternatives='属名或种加词、问法均值、已经知道的写前状态足以预测。',principle=RULE['forecast'],criteria=RULE['gate'],entrypoint_sha256=code,
        dataset=old['dataset']|dict(id=METHOD,exposure=RULE['material']),
        analysis=dict(method_version=METHOD,code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),
            selection=dict(rules=RULE,deps=deps,parents={k:v['receipt'] for k,v in hist['parents'].items()},history=file_sha(OUT/'history.json')),
            required_artifact_roles=['questions','case_results','native_field','results']))
    validate_plan(p);save(OUT/'protocol.json',p)
    c=Client(token_file=token);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=c.start(pf,'species-write-'+digest(p)[:18],'analysis_only',WHY,hist['parents'][PARENT.name]['run'])
    save(OUT/'registration.json',reg);shutil.copyfile(__file__,OUT/'test.py');print(reg['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        p=read(OUT/'protocol.json');assert read(OUT/'registration.json')['id'] and file_sha(Path(__file__))==p['entrypoint_sha256']
        assert all(file_sha(Path(__file__).with_name(n))==sha for n,sha in p['analysis']['selection']['deps'].items())
        from species_write_measure import run
        run(p)
