"""Register an offline test of support-preserving BF16 sign-reflection controls."""
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

from object_colour_route_attain import D as MID, PARENT as PILOT, ROOT, MODEL, Client, checked_dir, digest, file_sha, lines, read, save, validate_plan
from object_colour_route_readiness import verified_parent


ENTRY=Path(__file__).resolve()
D=PILOT.parent/'object_colour_route_reflection_v1'
TITLE='晚读原位的 BF16 位移能否逐坐标反号并保持等幅'
METHOD='unaided-late-bf16-support-preserving-reflection.v1'
WHY='复用 3277 和 3278 的真实原生残差端点，离线检验逐坐标等幅反号能否避开原旋转的量化间隙并与阻断方向近于正交。'
RULE=dict(
    material='All 640 archived final-query triples from eight exposed cases, two early states and 40 layers (3277), and four middle-query triples from 3278. No additional prompts, hidden intermediate vectors or forward passes. Keep both observed failed-dose positions. Seal the case and field hashes before calculation.',
    operator='Use R original BF16 residual and E actual source-blocked endpoint. D=FP32(E)-FP32(R). Coordinate i is eligible iff D_i is nonzero and BF16(FP32(R_i)-D_i)-FP32(R_i) is exactly -D_i. Build the delivered endpoint from E and feasible reflected coordinates. Verify exact equality of absolute displacement in all coordinates. Require nonzero magnitude and absolute delivered cosine to the true block no more than .10, equivalent to flipped squared energy fraction about .45..55. Pass/fail near the bound decided by exact dyadic sums.',
    candidate='For eligible weights D_i², omit weights >.55 of total from the regular search (absolute tolerance guard near machine boundaries); try descending, ascending and eight seed-fixed random orderings using two greedy variants around half energy, at most 20 passes. Select closest to half by exact squared energy. A failed search is unresolved unless the exact maximum eligible energy after excluding individually too-heavy coordinates is below .45. Report zero-dose separately. Same budgets for unconstrained proposal except ignoring individual BF16 eligibility.',
    baselines='Compare the archived rotated endpoint, the single global minus sign after BF16 rounding, and unconstrained coordinate sign selection using the same search. Report actual norm ratio, signed/absolute cosine to D, absolute-coordinate equality and BF16 fidelity to the proposed direction; for archived rotate evaluate its alignment to the intended full coordinate rotation. For controls allow the prior 10% amplitude tolerance or absolute .01 below .01, combined with absolute cosine <=.10, and show coordinate amplitude equality separately. No scientific outcome scores consulted.',
    gate='Target middle sites and archived final queries are separate subsets. Report layers, early-state arm, all unresolved/infeasible cases and count per original question. No claim about all intermediate or accumulated trajectories, native recovery after editing, answer quality, or color specificity. A new GPU design requires proposed and researcher approval per AGENTS.md.',
)


def freeze(token_file):
    checked_dir(D,1024*2**20,operation=TITLE)
    if (D/'registration.json').exists():
        print(read(D/'registration.json')['id'],flush=True)
        return
    c=Client(token_file=token_file)
    searches=[]
    for field,term in [('method',METHOD)]+[('q',k) for k in ('逐坐标反号','同位等幅','反转能量','BF16 等幅方向','原位控制')]:
        x=c.request('/runs?'+urlencode({field:term,'limit':100}))
        searches.append(dict(field=field,term=term,total=x['total'],items=[(v['id'],v['plan']['title']) for v in x['items']]))
    assert not searches[0]['total']
    parents={PILOT.name:verified_parent(c,PILOT,['protocol.json','questions.jsonl','case_results.jsonl','calibration-fields.npz','conclusion.json','dose-failures.json']),
             MID.name:verified_parent(c,MID,['protocol.json','questions.jsonl','case_results.jsonl','site-fields.npz','scale-proofs.json','capture.json','conclusion.json'])}
    save(D/'history.json',dict(searches=searches,parents=parents,increment=WHY))
    assert file_sha(PILOT/'questions.jsonl')==file_sha(MID/'questions.jsonl')
    shutil.copyfile(PILOT/'questions.jsonl',D/'questions.jsonl')
    sources=('object_colour_route_reflect.py','object_colour_route_reflect_math.py','object_colour_route_dose.py','object_colour_route_attain_proof.py')
    code={n:file_sha(ENTRY.with_name(n)) for n in sources}
    lock=dict(rules=RULE,code=code,history=file_sha(D/'history.json'),questions=file_sha(D/'questions.jsonl'),
              tokenizer=file_sha(MODEL/'tokenizer.json'))
    save(D/'freeze.json',lock)
    plan=read(PILOT/'protocol.json')|dict(title=TITLE,objective=WHY,entrypoint_sha256=code[ENTRY.name],execution_args=['measure'],
        hypothesis='在原生 BF16 位移上，部分位置存在可精确等幅且近于正交的合法反号集合。',
        principle=RULE['operator'],criteria=RULE['gate'],alternatives='坐标可翻能量不足、候选搜索漏解或 BF16 舍入改变已设计的对照幅度。',
        analysis=dict(method_version=METHOD,code_sha256=digest(code),scoring_sha256=code['object_colour_route_reflect_math.py'],
            selection=dict(freeze=file_sha(D/'freeze.json'),rules=RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan);save(D/'protocol.json',plan)
    pf=c.preflight(plan);save(D/'preflight.json',pf);src=parents[PILOT.name]['run']
    assert any(r['run_id']==src and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
    assert not any('same_analysis_key' in r['reasons'] for r in pf['matches'])
    done=c.start(pf,'bf16-reflect-'+digest(plan)[:18],'analysis_only',WHY,src)
    save(D/'registration.json',done);shutil.copyfile(ENTRY,D/'test.py')
    print(done['id'],[(s['term'],s['total']) for s in searches],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='measure':
        from object_colour_route_reflect_math import measure
        measure()
