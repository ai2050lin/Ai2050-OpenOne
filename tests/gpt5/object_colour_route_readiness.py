"""Preflight and freeze a CPU audit of the B20 early route using existing native fields."""
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

from eat_association_colour import Client, MODEL, checked_dir, digest, file_sha, lines, read, save, validate_plan
from full_request_shift import D as TRANSFER, TRAIN, write_lines


ENTRY = Path(__file__).resolve()
D = TRANSFER.parent / 'object_colour_route_readiness_v1'
METHOD = 'unaided-b20-native-donor-route-readiness.v1'
TITLE = '无档案物名末位的 B20 写入能否用同题异请求和等幅供体对照'
WHY = '复用同物仅改 word/color 的原生场，逐位复核提问前 B20 的 MLP 写入及与异物供体同位替换的 BF16 剂量。核对晚读与中继路径所需而现有档案缺失的读出。'
RULE = {
    'material': 'Use the 53 open discovery and 42 previously exposed evaluation noun families, plus retain the four existing sentinels. Use only the registered exact paired word/color inputs. Reuse the 21 existing disjoint evaluation pairs, never rematch after outcomes. In discovery partition by coarse category, same absolute noun-token indices, identical token IDs outside the noun in each request, and same request/final positions. Sort each group by a SHA-derived fixed key and pair neighbors. Distinct families only. No answer or EAT score for matching.',
    'primary': 'At the last noun token of zero-based block B20, read archived BF16 post-attention residual R, current MLP output W and after-MLP Y. Require bit-identical R, W, and Y between word and color and replay round_bf16(R+W)=Y in both requests. For each exactly aligned pair, both directions independently replace W with the true donor W and read delivered displacement round_bf16(R+Wd)-Y. Same-site control rolls this displacement by 173 coordinates, flips even signs and uses the archived three-attempt rescale recipe at native Y. Reuse absolute L2 tolerance .01 for target <.01 and relative 10% otherwise. Keep zero dose and both directions. Also compare the exact replacement with rounding Y+(Wd-W), record coordinate mismatches and L2 discrepancy. No inference downstream.',
    'scope': 'Archived exact match only. Single position, zero-based B20 MLP output and FP32 subtraction of BF16 endpoints. This audit neither chooses a layer from scores nor measures a forward intervention. Native output text and whole prompt only from the exposed parents. Original gates of 36 independent prediction pairs, 24 verified close different-color fact pairs, and 18 stable disagreements stay separate. Numeric readiness at the early site cannot qualify late read or confirm physical color memory.',
    'route': 'The proposed late operation must keep native QK logits and softmax weights, removing only the selected noun-source V/O terms at queries from the request onward, independently within each level of the early arm. Compare same-source, same-query, same-layer dose and a within-arm native restore. Distinguish direct noun transport from late reading of pre-request non-noun positions. An early effect surviving a direct noun cut permits a relay through non-noun tokens; an interaction alone does not identify a memory site. Verify retained raw Q/K/V/O and jointly intervened trajectories before any claim. These are planned tests.',
}


def verified_parent(client, folder, names):
    local = read(folder / 'server-receipt.json')
    remote = client.request('/runs/' + local['run_id'] + '/receipt?verify=true')
    assert remote['readback_verified'] and not remote['missing_core_roles']
    assert local['receipt_sha256'] == remote['receipt_sha256']
    expected = {a['name']: a['sha256'] for a in remote['artifacts']}
    hashes = {n: expected[n] for n in names}
    assert all(file_sha(folder / n) == h for n, h in hashes.items())
    return dict(run=remote['run_id'], receipt=remote['receipt_sha256'], files=hashes)


def freeze(token_file):
    if (D / 'registration.json').exists():
        print(read(D / 'registration.json')['id'], flush=True)
        return
    checked_dir(D, 2**30, operation=TITLE)
    client = Client(token_file=token_file)
    searches = []
    for field, term in [('method', METHOD)] + [('q', term) for term in
            ('物名早写', '物名回读', 'B20 物名', '冒号位置', '联合阻断', '同位同剂量', '关联词请求')]:
        r = client.request('/runs?' + urlencode({field: term, 'limit': 100}))
        searches.append(dict(field=field, term=term, total=r['total'],
                             items=[(v['id'], v['plan']['title']) for v in r['items']]))
    assert not searches[0]['total'], '相同方法已登记，检查回执并复用'
    native_specs = [(TRAIN, '')] + [(TRANSFER, arm + '/') for arm in ('word', 'color')]
    parents = {
        TRAIN.name: ['protocol.json', 'questions.jsonl', 'native-answers.jsonl'],
        TRANSFER.name: ['protocol.json', 'questions.jsonl', 'material.json', 'conclusion.json', 'case_results.jsonl'],
        'early_fine_colour_v1': ['conclusion.json', 'capture.json', 'protocol.json'],
        'request_fine_delta_v1': ['conclusion.json', 'capture.json', 'protocol.json'],
        'colon_reread_v1': ['conclusion.json', 'capture.json', 'protocol.json', 'next-history.json'],
        'colon_source_dose_v1': ['conclusion.json', 'capture.json', 'protocol.json'],
        'colon_attainability_v1': ['conclusion.json', 'protocol.json'],
        'colon_continuation_v1': ['conclusion.json', 'protocol.json'],
        'full_request_prior_mixture_v1': ['conclusion.json', 'protocol.json'],
        'eat_association_reference_v1': ['conclusion.json', 'material-lock.json', 'protocol.json'],
    }
    for folder, prefix in native_specs:
        native_name = prefix + 'native.json'
        native = read(folder / native_name)
        parents[folder.name].extend([native_name, *(prefix + n for n in native['files'])])
        if prefix:
            parents[folder.name].append(prefix + 'native-answers.jsonl')
    history = {folder: verified_parent(client, D.parent / folder, names) for folder, names in parents.items()}
    save(D / 'history.json', dict(utc=datetime.now(timezone.utc).isoformat(), searches=searches,
                                  parents=history, increment=WHY))
    qs = lines(TRANSFER / 'questions.jsonl')
    assert len(qs) == 88 and sum(q['anchor'] for q in qs) == 4
    shutil.copyfile(TRANSFER / 'questions.jsonl', D / 'questions.jsonl')
    discovery = [q for q in lines(TRAIN / 'questions.jsonl') if q['condition'] in ('word', 'color')]
    assert len(discovery) == 106 and len({q['id'] for q in discovery}) == 53
    write_lines(D / 'discovery-questions.jsonl', discovery)
    seal = dict(rules=RULE, history=file_sha(D / 'history.json'), tokenizer=file_sha(MODEL / 'tokenizer.json'),
                evaluation=file_sha(D / 'questions.jsonl'), discovery=file_sha(D / 'discovery-questions.jsonl'),
                code={n: file_sha(ENTRY.with_name(n)) for n in (ENTRY.name, 'object_colour_route_dose.py')})
    save(D / 'freeze.json', seal)
    base = read(TRANSFER / 'protocol.json')
    assert base['acquisition']['model_snapshot'] == read(TRAIN / 'protocol.json')['acquisition']['model_snapshot']
    plan = base | dict(title=TITLE, objective=WHY, entrypoint_sha256=seal['code'][ENTRY.name],
        execution_args=['measure'], principle=RULE['primary'], criteria=RULE['scope'],
        hypothesis='同物两种请求的 B20 物名末位写入逐位一致。旧的同类异物精确配对能提供可配剂量的早期写入替换。',
        alternatives='词形和位置失配、舍入影响、真实词汇先验、中继 token 和更晚再次从物名读取。',
        analysis=dict(method_version=METHOD, code_sha256=digest(seal['code']), scoring_sha256=seal['code']['object_colour_route_dose.py'],
            selection=dict(freeze=file_sha(D / 'freeze.json'), rules=RULE),
            required_artifact_roles=['questions', 'case_results', 'results', 'evidence']))
    validate_plan(plan)
    save(D / 'protocol.json', plan)
    receipt = client.preflight(plan)
    save(D / 'preflight.json', receipt)
    src = history[TRANSFER.name]['run']
    assert any(m['run_id'] == src and 'same_acquisition_key' in m['reasons'] for m in receipt['matches'])
    assert not any('same_analysis_key' in m['reasons'] for m in receipt['matches'])
    registration = client.start(receipt, 'early-route-' + digest(plan)[:18], 'analysis_only', WHY, src)
    save(D / 'registration.json', registration)
    shutil.copyfile(ENTRY, D / 'test.py')
    print(registration['id'], [(row['term'], row['total']) for row in searches], flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'freeze':
        freeze(sys.argv[2])
    elif sys.argv[1] == 'measure':
        from object_colour_route_dose import measure
        measure()
