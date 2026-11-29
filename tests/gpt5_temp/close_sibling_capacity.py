"""Archive the two nonplant discovery panels and validate same-case retrieval."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from urllib.parse import urlencode
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/gpt5'), str(ROOT)]
from sibling_colour_capacity import OUT, WHY, Client, file_sha, read, save
from fresh_identity_view import PAGE
from readback_produce_state import verify
from close_dual_name_colour import finish


def publish(folder, reason, roles, scripts, token):
    for name in scripts:
        shutil.copyfile(ROOT/'tests/gpt5'/name, folder/name)
        roles[name] = 'reproducibility'
    manifest = folder/'archive-files.json'
    save(manifest, dict(schema='research_test_files.v1', files=[
        dict(path=n, role=v, retention='important') for n,v in roles.items()]))
    expected = {n:file_sha(folder/n) for n in roles}
    client = Client(token_file=token)
    rid = read(folder/'registration.json')['id']
    result = client.request('/runs/'+rid)
    current = result.get('receipt') or {}
    previous = {a['name']:a['sha256'] for a in current.get('artifacts', [])}
    if previous != expected:
        client.submit(rid, manifest, 'completed', reason, current.get('manifest_sha256'))
    receipt = client.request('/runs/'+rid+'/receipt?verify=true')
    assert receipt['readback_verified'] and not receipt['missing_core_roles']
    assert expected == {a['name']:a['sha256'] for a in receipt['artifacts']}
    save(folder/'server-receipt.json', receipt)
    checkpoint = folder/'readback.json'
    done = read(checkpoint) if checkpoint.exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(verify, client, folder, a):a for a in receipt['artifacts']
                   if done.get(a['name']) != a['sha256']}
        for f in as_completed(pending):
            done[pending[f]['name']] = f.result()
            save(checkpoint, done)
            print(len(done), '/', len(expected), 'read back', pending[f]['name'], flush=True)
    assert done == expected
    plan = read(folder/'protocol.json')
    matches = client.preflight(plan)['matches']
    match = next(x for x in matches if x['run_id']==rid)
    assert match['suggestion']=='reuse_results' and 'same_analysis_key' in match['reasons']
    decision=read(folder/'registration.json')['decision']
    assert match['new_validation']==(None if decision=='new_acquisition' else reason)
    listing = client.request('/runs?'+urlencode(dict(method=plan['analysis']['method_version'], limit=15)))
    assert any(x['id']==rid and x['reason']==reason for x in listing['items'])
    save(folder/'closeout.json', dict(run=rid,work=folder.relative_to(ROOT).as_posix(),
         receipt=receipt['receipt_sha256'],artifacts=len(done),missing=receipt['missing_core_roles'],
         review=receipt['evidence_status'],duplicate=match,reason=reason,decision=decision))


def common_roles():
    return {'test.py':'script', 'questions.jsonl':'questions','protocol.json':'protocol',
            'case_results.jsonl':'case_results','conclusion.json':'results','output.log':'log',
            'preflight.json':'reproducibility','registration.json':'reproducibility','history.json':'reproducibility',
            PAGE:'derived','研究结果.md':'derived','lookup.json':'derived','validation.json':'evidence',
            'browser.json':'reproducibility','view-check.json':'reproducibility'}


def confirm_names(folder, names, label):
    from build_object_colour_index import lookup
    for name in names:
        buf=StringIO()
        with redirect_stdout(buf):
            lookup(name)
        hits=[json.loads(line) for line in buf.getvalue().splitlines() if label in line]
        assert len({r['case'] for r in hits})==2 and all(Path(r['replay'].split('#')[0]).is_file() for r in hits)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        b=read(OUT/'browser.json')
        assert b['cases']==208 and len(b['checked'])==2 and not b['errors']
        roles=common_roles() | {'pairs.jsonl':'evidence','format-audit.json':'evidence',
            'catalog-audit.json':'evidence','material.json':'evidence','reproducibility.json':'reproducibility'}
        publish(OUT,WHY,roles,['sibling_colour_capacity.py','sibling_capacity_review.py','within_class_colour.py',
            'real_object_color_material.py','fresh_identity_view.py','fresh_identity_view.html',
            'test_sibling_capacity.cjs','build_object_colour_index.py'],sys.argv[2])
    elif sys.argv[1]=='memo':
        views=read(OUT/'view-check.json')['panels']
        confirm_names(OUT,[v['source']['name'] for v in views],'非植物近类与固定旗角的完整回答容量')
        finish(OUT,OUT,3189,'非植物近类与固定旗角的完整回答容量及首词上界',PAGE)
        print('Verified both name lookups and appended the GPT5 research memo.')
