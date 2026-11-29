"""Register a test of native down-projection geometry on the existing flower panel."""
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from colour_unit_gain import RAW,CONDITIONAL,OUT as PRIOR
from colour_unit_community import BASE,Client,checked_dir,digest,file_sha,read,save,validate_plan

OUT=BASE/'colour_write_gain_v1'
TITLE='同一物种对的跨问法预测优势经过末层写入后还剩多少'
METHOD='qwen14b-crosswording-down-projection-gain.v1'
WHY='复用相同192条留出对比、预测器和冻结的32单元，在真实下投影的残差空间检验预测收益，定量区分组内、组外和两者交叉项，并与列范数及随机预算对照。'
RULE=dict(material='Exact 3234/35/36: 1152 open allowlisted endpoints, 576 pairs, 192 held contrasts (24 families by 2 genera by F3-F6); no training, new prompts, lockbox or model generation. Raw A and residual conditional on actual first token; fixed slopes and top32 lists, variance top32 and 128 uniform sets per field from parent frozen-units. Persist that file before evaluation. Preserve prior concentration, physical pair 0/24 and strict matched outputs 4/1.',
 geometry='For signed forecast errors e=t-forecast, W is snapshot B39 mlp.down_proj, 5120 by 17408, BF16 source. Compute in float64. For each own/peer (and zero whole baseline) compare A norm squared, diagonal-only sum_i ||w_i||² e_i² and actual ||We||². Relative improvement (peer-own)/peer separately for each space; report squared-unit energies and per-edge per-output-coordinate RMSE. Never divide energies in different spaces as a memory fraction. For selected S=32 and complement R, each arm has energies S=||W_S e_S||², R=||W_R e_R||², X=2<W_S e_S,W_R e_R>; their differences sum to total gain. Positive X means error vectors align for that predictor; peer-minus-own X has different interpretation. Also give a symmetric descriptive split S+X/2; no exclusive causal assignment. Save squared errors for each held item, group and control. Aggregate each family equally.',
 boundary='Verify same snapshot via the project snapshot, BF16 tensor identity and tensor hash; check unique case ID, source run/shard hash, row ID and A bits. Read only open rows. From original BF16 last-token post-attention residual post and block output y compare y to BF16(post+BF16(WA)); reference y-post includes rounding. Count exact coordinates, exact endpoints, max/relative L2 error; never label unrounded WA as directly measured. For a native boundary support claim require all available 1152 endpoints, each relative L2 norm of reconstructed y vs y <=.001 and >=99.9% of all rounded coordinates exactly equal. If direct down-projection hook absent label it; failures do not erase computable weight geometry. Persist actual post,y native bits and raw boundary per case.',
 gates='Two fields evaluated independently on the same held families and all four frames. Primary: projected own RMSE beats peer and zero >=5% and each paired family bootstrap lower >0 (.0125 one-sided for 4 tests); individually all 4 frames direction positive. Secondary: complement gain >0 in every frame of both fields and lower >0 (.025). Positive or negative cross gain direction claim per field only when all four frames share sign and paired 97.5% two-sided interval excludes zero. Top32 majority uses S+X/2 vs half total, .025 one-sided lower >0 in both fields and positive full gain all frames. Compare 128 frozen random sets and variance top32 on same splits; report overlap/uncertainty and previously insufficient matched substitutes, do not replace them. Bootstrap whole 24 families 10000 draws seed 3237. Report opposite cases, wrong outputs, strict and exact-support strata, no inference about word selection from geometric error alone.')
DEPS=['colour_project_measure.py','colour_project_boundary.py','colour_project_score.py','colour_gain_measure.py']
FILES={PRIOR:('protocol.json','frozen-units.json','conclusion.json','edge-results.jsonl','case_results.jsonl','native.npz','lookup.json','questions.jsonl'),RAW:('pairs.jsonl','sources.json'),CONDITIONAL:('held-means.npz','residual-edges.jsonl')}

def history(token):
    checked_dir(OUT,850*2**20,operation=TITLE)
    c=Client(token_file=token);queries=[]
    for field,term in [('method',METHOD),*(('q',s) for s in ('下投影','预测优势','写入误差','列范数','交叉项','跨问法','同一物种对','末层单元','末层归因','竞争词'))]:
        q=c.request('/runs?'+urlencode({field:term,'limit':90}))
        queries.append(dict(query=term,total=q['total'],hits=[(r['id'],r['plan']['title']) for r in q['items']]))
    old=read(RAW/'history.json')['parents'];parents={}
    for d in [PRIOR,RAW,CONDITIONAL,BASE/'flower_before_write_v1',BASE/'colour_activation_readout_v1',BASE/'colour_word_communities_v1',BASE/'flower_genus_frame_cross_v1',BASE/'flower_name_rectangles_v1']:
        src=old[d.name] if d.name in old else read(d/'closeout.json')
        ack=c.request('/runs/'+src['run']+'/receipt?verify=true')
        assert ack['readback_verified'] and ack['receipt_sha256']==src['receipt']
        parents[d.name]=dict(run=src['run'],receipt=src['receipt'],files={x['name']:x['sha256'] for x in ack['artifacts']})
    save(OUT/'history.json',dict(queries=queries,parents=parents,increment=WHY))
    print([(q['query'],q['total']) for q in queries],flush=True)

def freeze(token):
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0
    for d,files in FILES.items():
        assert all(file_sha(d/n)==h['parents'][d.name]['files'][n] for n in files)
    for n in ('questions.jsonl','frozen-units.json'):shutil.copyfile(PRIOR/n,OUT/n)
    old=read(PRIOR/'protocol.json');code=file_sha(Path(__file__));deps={n:file_sha(Path(__file__).with_name(n)) for n in DEPS}
    p=old|dict(title=TITLE,objective=WHY,hypothesis='同物对在MLP活动空间的跨问法预测优势也存在于真实B39下投影写入中。',alternatives='大幅值单元写入列范数、列间方向抵消、两种供体的输出先验和基础残差。',principle=RULE['geometry'],criteria=RULE['gates'],entrypoint_sha256=code,execution_args=['analyse'],
      dataset=old['dataset']|dict(id=METHOD,exposure=RULE['material']),analysis=dict(method_version=METHOD,code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),
        selection=dict(rules=RULE,deps=deps,parents={k:v['receipt'] for k,v in h['parents'].items()},history=file_sha(OUT/'history.json'),frozen_units=file_sha(OUT/'frozen-units.json')),
        required_artifact_roles=['questions','case_results','native_field','results']))
    validate_plan(p);save(OUT/'protocol.json',p);c=Client(token_file=token);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    r=c.start(pf,'write-gain-'+digest(p)[:18],'analysis_only',WHY,h['parents'][PRIOR.name]['run']);save(OUT/'registration.json',r)
    shutil.copyfile(__file__,OUT/'test.py');print(r['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        p=read(OUT/'protocol.json');assert read(OUT/'registration.json')['id'] and file_sha(Path(__file__))==p['entrypoint_sha256']
        assert all(file_sha(Path(__file__).with_name(n))==v for n,v in p['analysis']['selection']['deps'].items())
        from colour_project_measure import run
        run(p)
