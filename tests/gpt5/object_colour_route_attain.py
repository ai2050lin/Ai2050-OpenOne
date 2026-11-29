"""Freeze the previously failed intermediate-query dose audit before native recapture."""
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

from object_colour_route_pilot import D as PARENT, TRAIN, MODEL, ROOT, Client, checked_dir, digest, file_sha, lines, read, save, validate_plan
from object_colour_route_readiness import verified_parent
from deploy.test_archive_client import runtime_identity


ENTRY=Path(__file__).resolve()
D=PARENT.parent/'object_colour_route_dose_attainability_v1'
METHOD='unaided-native-route-intermediate-bf16-attainability.v1'
TITLE='无档案晚读两个中间位置的原 BF16 等幅方向能否达到剂量'
WHY='复用同一开放试跑，只补两个原失败查询及同行对照的 BF16 写入端点，检验原固定旋转方向在有序标量格上的剂量可达性。'
RULE=dict(
    material='Use the eight exposed Phase 3585 exact prompts only. The only targets are the two frozen rows of dose-failures.json. For each, take the original other member under the same request, early arm, layer, position, token ID, same source indices and outside-name tokens if that exact comparator passed the parent dose check; never use another query as a surrogate. Preserve native 8x80 original batches and lanes. No further generation or target changes.',
    recapture='Reuse the frozen CUDA kernel for Phase 3585 first-step calibration. Verify all eight native full-vocab BF16 vectors, all early B20 field endpoints and all original dose scalars bitwise. At each of the two target queries and at most two paired controls save the BF16 native post-O residual R, actual blocked endpoint, original selected sham endpoint and all three scales and attempted BF16 endpoints. Verify the same selected endpoint with the original rotate_at. Retain Q, noun K/V and attention at the actual query, no generated suffix. The exact original source and all rotation tensors use the prior dtype and operator ordering.',
    proof='Original candidate direction is the exact actual displacement rolled by 173 with even signs negated. For FP32 nonnegative scales with uint32 ranks from zero to 16, perform separate FP32 multiply/add, BF16 RNE and FP32 subtraction. Sawtooth values are coordinatewise monotone in magnitude; find first and last scale meeting fixed 10% norm window via exact rational squared norm. Supplement with parent float32 norm tolerance checks and a widened 0.2% window only for robustness of impossibility claims; never count its witnesses as passing. Check finite cap past high dose to certify larger scales excluded; otherwise explicitly bounded. For certified amplitude witnesses measure cosine vs ideal rotated direction and actual block, use pre-existing cosine >=.95 from Phase 3561 as the direction criterion for proposing replacement in next pilot. Try nearest and boundary candidates, use exact monotone endpoint branch upper bound for cosine, <=96 intervals; keep unresolved ranges if proof incomplete. Save adjacent endpoints and partition or witnesses. Check all reported boundary and witness candidates bitwise on CUDA.',
    gate='Require matching originals and exact CPU/CUDA endpoint, and old target, tolerance and direction. Recovered exact source records alone do not validate accumulated trajectories, scope limited to these discovered local sites. No change to original 36/24/18 independent gates.',
    budget='Single layer-streamed CUDA BF16 prefill, zero new prompt families and zero new continuation. Disk budget 1.5 GiB and fixed finite calculation. Full frozen proof and result readback.',
)


def freeze(token):
    checked_dir(D,1536*2**20,operation=TITLE)
    if (D/'registration.json').is_file():
        print(read(D/'registration.json')['id'],flush=True)
        return
    c=Client(token_file=token)
    queries=[]
    for field,value in [('method',METHOD)]+[('q',x) for x in ('BF16 等幅方向','中间位置','舍入台阶','标量缩放','早期 B20 写入','逐层剂量')]:
        v=c.request('/runs?'+urlencode({field:value,'limit':100}))
        queries.append(dict(field=field,term=value,total=v['total'],items=[(x['id'],x['plan']['title']) for x in v['items']]))
    assert not queries[0]['total']
    A=D.parent/'colon_attainability_v1'
    p=verified_parent(c,PARENT,['protocol.json','questions.jsonl','calibration.json','conclusion.json','dose-failures.json',
        'case_results.jsonl','calibration-fields.npz','freeze.json','object_colour_route_pilot_sweep.py'])
    pa=verified_parent(c,A,['protocol.json','conclusion.json','colon_attain_solver.py'])
    native=read(TRAIN/'native.json');vocab=read(TRAIN/'vocab.json')
    tr=verified_parent(c,TRAIN,['protocol.json','questions.jsonl','native-answers.jsonl','native.json','vocab.json',*native['files'],*vocab['files']])
    save(D/'history.json',dict(queries=queries,increment=WHY,parents={PARENT.name:p,A.name:pa,TRAIN.name:tr}))
    qq=lines(PARENT/'questions.jsonl');cases={q['case_id']:q for q in qq}
    cal={v['case']:v for v in read(PARENT/'calibration.json')['cases']}
    prior=read(PARENT/'dose-failures.json')['failures'];assert len(prior)==2
    picks=[]
    for row in prior:
        source=cases[row['case']]; control=cases[source['donor']]; pos=row['token_position']
        arm,layer=row['early_arm'],row['layer']
        assert source['input_ids'][pos]==row['token_id'] and pos<len(source['input_ids'])-1
        assert source['span']==control['span'] and source['sites']==control['sites']
        assert source['condition']==control['condition'] and source['request_position']==control['request_position']
        assert all(a==b for j,(a,b) in enumerate(zip(source['input_ids'],control['input_ids'],strict=True)) if j not in source['span'])
        for case in (source,control):
            inds=pos-case['request_position']
            doses=cal[case['case_id']]['dose'][arm][layer]
            actual,sham=doses[0][inds],doses[1][inds]
            failed=case==source
            tol=.1*actual if actual>=.01 else .01
            assert (abs(actual-sham)>tol)==failed
            if failed:assert (actual,sham)==(row['norm'],row['control'])
            picks.append(dict(case=case['case_id'],noun=case['noun'],early_arm=arm,layer=layer,position=pos,
                              token_id=row['token_id'],request=case['condition'],parent_actual=actual,parent_sham=sham,failed=failed))
    assert len({p['case'] for p in picks})==4
    shutil.copyfile(PARENT/'questions.jsonl',D/'questions.jsonl')
    names=['tests/gpt5/object_colour_route_attain.py','tests/gpt5/object_colour_route_attain_native.py',
        'tests/gpt5/object_colour_route_attain_proof.py','tests/gpt5/object_colour_route_pilot_native.py',
        'tests/gpt5/object_colour_route_pilot_sweep.py','tests/gpt5/colon_attain_solver.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py']
    hashes={n:file_sha(ROOT/n) for n in names}
    assert hashes[names[4]]==p['files']['object_colour_route_pilot_sweep.py'] and hashes[names[5]]==pa['files']['colon_attain_solver.py']
    frozen=dict(rules=RULE,sites=picks,code=hashes,history=file_sha(D/'history.json'),
                questions=file_sha(D/'questions.jsonl'),tokenizer=file_sha(MODEL/'tokenizer.json'))
    save(D/'freeze.json',frozen)
    base=read(PARENT/'protocol.json');h=hashes[names[0]]
    plan=base|dict(title=TITLE,objective=WHY,hypothesis='两处失败至少一处可能是三步标量搜索漏掉了满足原定量阈值的 BF16 台阶。',
        principle=RULE['proof'],criteria=RULE['gate'],alternatives='算子未复现、浮点舍入间隙、方向变化或有限证明仍未判定。',
        entrypoint_sha256=h,execution_args=['run'],dataset=base['dataset']|dict(id=METHOD,revision='1',split_manifest_sha256=file_sha(D/'freeze.json'),exposure=RULE['material']),
        acquisition=base['acquisition']|dict(code_sha256=digest(hashes),entrypoint_sha256=h,environment_sha256=digest(runtime_identity()),
            capture=dict(layers=[26,29],readouts=['intermediate query 51','native first vocabulary'],boundary=RULE['recapture'])),
        analysis=dict(method_version=METHOD,code_sha256=digest(hashes),scoring_sha256=hashes[names[2]],selection=dict(freeze=file_sha(D/'freeze.json'),rules=RULE),
                      required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan);save(D/'protocol.json',plan)
    pre=c.preflight(plan);save(D/'preflight.json',pre)
    assert not any(set(x['reasons'])&{'same_acquisition_key','same_analysis_key'} for x in pre['matches'])
    reg=c.start(pre,'mid-dose-'+digest(plan)[:18],'new_acquisition',WHY)
    save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py')
    print(reg['id'], [(q['term'],q['total']) for q in queries],picks,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':
        from object_colour_route_attain_native import run
        run()
