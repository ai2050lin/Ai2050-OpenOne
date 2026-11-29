"""Verify the frozen spelling study, publish its evidence, then check noun lookup."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/gpt5'), str(ROOT)]
from fine_spelling_history import D, FINE, REQUEST, TITLE, WHY, Client, read, save, file_sha
from b29_cache_review import PAGE
from close_sibling_capacity import common_roles, publish, finish


def search(token):
    client = Client(token_file=token)
    queries = [('method', 'fine-colour-complete-spelling-logprob.v1')]
    queries.extend(('q', term) for term in ('细色词', '完整词序列', '条件第二词', '词形', '多词元', '教师强制', '首分片'))
    results = []
    for field, term in queries:
        reply = client.request('/runs?' + urlencode({field:term, 'limit':100}))
        results.append(dict(field=field, term=term, total=reply['total'],
                            items=[(r['id'], r['plan']['title']) for r in reply['items']]))
    parents = {}
    for folder in (FINE, REQUEST):
        closed = read(folder/'closeout.json')
        receipt = client.request('/runs/' + closed['run'] + '/receipt?verify=true')
        assert receipt['readback_verified'] and not receipt['missing_core_roles']
        assert receipt['receipt_sha256'] == closed['receipt']
        parents[folder.name] = dict(run=closed['run'], receipt=closed['receipt'])
    save(D/'next-history.json', dict(utc=datetime.now(timezone.utc).isoformat(), queries=results, parents=parents,
         question='保持原物名、问法和家族，用完整词的条件对数概率检验全部十四词的大小写迁移。',
         increment='现有九词结果缺少五个首字母大写词的条件续片。复用父档的首步词表，补齐条件第二步，同时比较首分片、同长度错续片及同拼写基线。'))
    print('Prior same-method results:', results[0]['total'], flush=True)


def archive(token):
    v = read(D/'validation.json')
    b = read(D/'browser.json')
    assert b['rows'] == v['full_case_rows'] == 754 and len(b['checked']) >= 10 and b['empty'] and not b['errors']
    assert v['calibrated'] and v['rows_with_logits'] == 466 and v['rank_checks'] == 1386 and v['score_entries'] == 22368
    assert read(D/'capture.json')['all_hashes_matched']
    deps = read(D/'protocol.json')['analysis']['selection']['dependencies']
    assert all(file_sha(ROOT/'tests/gpt5'/name) == expected for name, expected in deps.items())
    roles = common_roles()
    for name in ('spelling.json','capture.json','source-forecasts.jsonl','forecast-seal.json','family-metrics.jsonl','same-spelling-control.json'):
        roles[name] = 'evidence'
    roles['word-field.npz'] = 'native_field'
    roles['next-history.json'] = roles['wordnet-license.txt'] = 'reproducibility'
    shutil.copyfile(FINE/'wordnet-license.txt', D/'wordnet-license.txt')
    for source in (Path(__file__), ROOT/'tests/glm5/source_binding_resources.py'):
        shutil.copyfile(source, D/source.name)
        roles[source.name] = 'reproducibility'
    scripts = ('fine_spelling_study.py fine_spelling_history.py fine_spelling_readout.py fine_spelling_score.py '
               'fine_spelling_review.py fine_spelling_view.html test_fine_spelling.cjs fine_request_score.py '
               'fine_request_history.py fine_colour_history.py two_frame_history.py unaided_colour_memory.py '
               'b39_color_readout.py b29_cache_review.py build_object_colour_index.py').split()
    publish(D, WHY, roles, scripts, token)


def finalize():
    from build_object_colour_index import lookup
    indexed = defaultdict(set)
    for row in read(D/'lookup.json'):
        indexed[row['name']].add(row['id'])
    for name, ids in indexed.items():
        with redirect_stdout(StringIO()) as output:
            lookup(name)
        hits = [json.loads(line) for line in output.getvalue().splitlines() if TITLE in line]
        assert {h['case'] for h in hits if h['model_measured'] and Path(h['replay'].split('#')[0]).is_file()} == ids, name
    finish(D, D, 3261, TITLE, PAGE)
    print('Verified', len(indexed), 'name lookups.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['next', 'archive', 'memo'])
    parser.add_argument('--token-file')
    args = parser.parse_args()
    if args.action == 'memo':
        finalize()
    else:
        {'next': search, 'archive': archive}[args.action](args.token_file)
