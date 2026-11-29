"""Register the fixed two-pair open discovery pilot of early MLP and late V transport."""
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

from object_colour_route_readiness import D as PARENT, TRAIN, MODEL, Client, checked_dir, digest, file_sha, lines, read, save, validate_plan, verified_parent, write_lines
from deploy.test_archive_client import runtime_identity


ENTRY = Path(__file__).resolve()
ROOT = ENTRY.parents[2]
D = PARENT.parent / 'object_colour_native_route_pilot_v1'
METHOD = 'unaided-b20-late-v-native-pilot.v1'
TITLE = '无档案物名的早期 B20 写入和提问后直接读取原生试跑'
WHY = '在四个开放发现物名的两个原请求中校准早期原生 MLP 写入换入和保持 QK 的晚期物名 Value 阻断。分别核对原值、等幅对照、前缀不变和原生恢复。'
BATCH, WIDTH, CAP = 8, 80, 16
RULE = dict(
    material='Only open discovery pairs from 3276. Pick the first pair by sha([3277,ids]) in each of single-token and multi-token noun strata; both noun directions and exact color/word prompts. No evaluation or lockbox row. Preserve original 8x80 and batch lanes for step-zero; use archived ordinary discovery generation prefixes to reconstruct native active batch lanes each step for the two fixed sentinel case IDs (hash-first case in each request arm).',
    early='At B20 last noun token, replace the actual MLP output W with the archived aligned donor Wd and recompute BF16 R+Wd, preserving other positions and all inputs. Verify R,W,Y bitwise in clean. Verify native recovery by restoring W at the exact location. Add same-position rotated control to native early endpoint. Existing same-site 10 percent/0.01 norm calibration; rotate +173 and flip even residual coordinates.',
    late='At each B0–B39 query from the request token onward, reuse native Q and K, causal mask and RoPE. Compute the original SDPA and an SDPA with noun-source V rows zero (all grouped heads); only write the selected query rows and use original SDPA output before request. Do not renormalize. Measure local BF16 post-O residual shift and a same-position rotated matched shift at each query, separately on clean and early-swap trajectories. Restore by physically replacing the changed SDPA rows with their own unmodified values before O and recomputing. Store all query/time scalar dose fields and last-query full raw vectors, query/K/V from the native exact positions and B39 readout. Distinguish local branch increments from the final effect.',
    technical='Before accumulating the late change require all eight native full step-zero vocabularies and B20 fields bit-exact, both complete native sentinel greedy token sequences matched, all early endpoint/restore checks and same-position absolute dose error <=0.01 for doses <0.01 or relative error <=10% otherwise, all late calibration rows matching that same norm tolerance on both trajectories, nonzero total late norm, unchanged all visible positions before the request under late-only operation, and all own-state native restores exact. Any failure stops joint generation. Record site, magnitude and counterexamples. In accumulated arms check the same dose and prefix conditions on actual trajectories; complete the prefill diagnostics but if any fail, do not run further generation.',
    outcomes='If technical passes, run greedy late-only, early-only and joint plus three respective matched control trajectories with their own histories to EOS/cap16 and compare signed two-color log-mass gaps (reference provided to scorer only), full BF16 logits, rank, realized token, full text, stop type and first typed color vs ordinary word. Exposed 4-noun pilot only, no inference about specificity, memory, or generalization. Independent 36/24/18 gates remain as separate stages.',
    budget='Single native BF16 CUDA engine with layer streaming. At most 2.5 GiB additional D space including logs/temp. Persist step-zero data before proceeding and per-step progress. No independent confirmation data. Technical discovery pilot only.',
)


def freeze(token_file):
    checked_dir(D, 2560 * 2**20, operation=TITLE)
    if (D / 'registration.json').exists():
        print(read(D / 'registration.json')['id'], flush=True)
        return
    client = Client(token_file=token_file)
    searches = []
    for field, value in [('method', METHOD)] + [('q', x) for x in ('早期 B20 写入', '物名 Value', '物名回读', '冒号位置', '同位同剂量', '早期写入')]:
        r = client.request('/runs?' + urlencode({field:value, 'limit':100}))
        searches.append(dict(field=field, term=value, total=r['total'], items=[(x['id'],x['plan']['title']) for x in r['items']]))
    assert not searches[0]['total']
    manifests = {'native.json':read(TRAIN/'native.json')['files'], 'vocab.json':read(TRAIN/'vocab.json')['files']}
    needs = ['protocol.json','questions.jsonl','native-answers.jsonl','case_results.jsonl',*manifests]
    needs += [f for fields in manifests.values() for f in fields]
    parents = {TRAIN.name:verified_parent(client, TRAIN, needs), PARENT.name:verified_parent(client, PARENT,
        ['protocol.json','freeze.json','conclusion.json','pairs.jsonl','case_results.jsonl','discovery-questions.jsonl','b20-dose-fields.npz'])}
    save(D/'history.json', dict(searches=searches,parents=parents,increment=WHY))
    discovered = lines(PARENT/'discovery-questions.jsonl')
    table = {(q['id'],q['condition']):q for q in discovered}
    candidates = sorted((p for p in lines(PARENT/'pairs.jsonl') if p['panel']=='discovery' and p['matched']), key=lambda p:digest([3277,p['ids']]))
    assert len(candidates)==23
    picked = []
    for single in (True,False):
        picked.append(next(p for p in candidates if (len(table[p['ids'][0],'word']['span'])==1)==single))
    qmap = []
    for entry in picked:
        ids = entry['ids']
        for name, donor in (ids,ids[::-1]):
            for arm in ('word','color'):
                q, qd = table[name,arm], table[donor,arm]
                assert q['span']==qd['span'] and q['sites']==qd['sites'] and q['request_position']==qd['request_position']
                qmap.append(q|dict(donor=qd['case_id'],donor_name=qd['noun'],donor_colour=qd['expected'],pair=ids))
    originals = lines(TRAIN/'questions.jsonl')
    qmap.sort(key=lambda q:next(i for i,v in enumerate(originals) if v['case_id']==q['case_id']))
    assert len(qmap)==8 and len({q['family'] for q in qmap})==4
    write_lines(D/'questions.jsonl',qmap)
    sentinels = [min((q['case_id'] for q in qmap if q['condition']==arm),key=lambda k:digest([3277,k])) for arm in ('word','color')]
    files = ['tests/gpt5/object_colour_route_pilot.py','tests/gpt5/object_colour_route_pilot_native.py',
             'tests/gpt5/object_colour_route_pilot_sweep.py','tests/gpt5/object_colour_route_dose.py',
             'tests/gpt5/full_request_shift_score.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py']
    scripts = {n:file_sha(ROOT/n) for n in files}
    seal = dict(rules=RULE, scripts=scripts, history=file_sha(D/'history.json'),
        questions=file_sha(D/'questions.jsonl'), tokenizer=file_sha(MODEL/'tokenizer.json'), selected=picked,sentinels=sentinels)
    save(D/'freeze.json',seal)
    base=read(TRAIN/'protocol.json'); e=scripts[files[0]]
    plan=base|dict(title=TITLE,objective=WHY,entrypoint_sha256=e,execution_args=['run'],principle=RULE['late'],criteria=RULE['technical'],
        hypothesis='同一已测题的早期 B20 交换与固定 QK 的晚期 Value 运输均可在原模型校准。',
        alternatives='核函数布局、实际 BF16 剂量、选词格式、共享位置中继和后续残差旁路。',family_ids=sorted({r['family'] for r in qmap}),
        dataset=base['dataset']|dict(id=METHOD,revision='1',case_count=len(qmap),content_sha256=seal['questions'],questions_file_sha256=seal['questions'],split_manifest_sha256=file_sha(D/'freeze.json'),exposure=RULE['material']),
        acquisition=base['acquisition']|dict(code_sha256=digest(scripts),entrypoint_sha256=e,questions_file_sha256=seal['questions'],
           inputs_sha256=digest([q['input_ids'] for q in qmap]),environment_sha256=digest(runtime_identity()),
           capture=dict(layers=list(range(40)),readouts=['noun end','before request','request through final'],boundary=RULE['late'])),
        analysis=dict(method_version=METHOD,code_sha256=digest(scripts),scoring_sha256=scripts[files[2]],
            selection=dict(rules=RULE,freeze=file_sha(D/'freeze.json')),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan);save(D/'protocol.json',plan)
    receipt=client.preflight(plan);save(D/'preflight.json',receipt)
    assert not any(set(m['reasons'])&{'same_acquisition_key','same_analysis_key'} for m in receipt['matches'])
    reg=client.start(receipt,'native-route-'+digest(plan)[:18],'new_acquisition',WHY)
    save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py')
    print(reg['id'],[(r['term'],r['total']) for r in searches],[(r['noun'],r['condition']) for r in qmap],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':
        from object_colour_route_pilot_native import run
        run()
