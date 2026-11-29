"""Read the official workflow inventory and one archived case file. No model execution."""
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import digest


def audit(token_file, destination):
    client = Client(token_file=token_file)

    def get(path, *, binary=False):
        req = Request(client.base + path, headers=client.auth)
        try:
            with client.http.open(req, timeout=40) as response:
                return response.status, response.read() if binary else json.load(response)
        except HTTPError as exc:
            return exc.code, {}

    def document(path):
        status, payload = get(path)
        if status != 200:
            raise ValueError(f'GET {path} returned {status}')
        return payload

    started = datetime.now().astimezone().isoformat(timespec='seconds')
    base = '/api/test-archive'
    inv = document(base + '/runs?limit=200')
    rows = {r['id']: r for r in inv['items']}
    if len(rows) != inv['total']:
        raise ValueError('Inventory exceeds a single page or contains duplicate IDs')
    secondaries = [r for r in rows.values() if r['decision'] == 'analysis_only']
    counts = Counter((r['state'], r['archive_state']) for r in rows.values())
    verified = [r for r in rows.values() if r['archive_state'] == 'server_verified']
    totals = dict(unique_runs=len(rows), coverage=inv['coverage'],
                  with_preflight=sum(bool(r['preflight_id']) for r in rows.values()),
                  with_reason=sum(bool(r['reason'].strip()) for r in rows.values()),
                  plan_hash_ok=sum(r['plan_sha'] == digest(r['plan']) for r in rows.values()) if all('plan_sha' in r for r in rows.values()) else None,
                  with_native_target=sum(bool(r['plan']['acquisition']['capture'].get('targets')) for r in rows.values()),
                  verified=len(verified), science=dict(Counter(r['receipt'].get('evidence_status') for r in verified)),
                  decisions=dict(Counter(r['decision'] for r in rows.values())),
                  secondary_same_verified_source=sum(
                      (parent := rows.get(r.get('source_run_id'))) is not None and
                      parent['archive_state'] == 'server_verified' and parent['acquisition_key'] == r['acquisition_key']
                      for r in secondaries),
                  states=[dict(state=k[0], archive=k[1], n=v) for k,v in sorted(counts.items())])
    for role in ['case_results', 'native_field']:
        totals[role] = sum(any(a.get('role') == role and a.get('availability') == 'uploaded'
                                for a in (r['receipt'] or {}).get('artifacts', [])) for r in rows.values())
    rid = 'b39-input-coord-8bab298d848997a4ef1a2a'
    run = rows[rid]
    method = run['plan']['analysis']['method_version']
    query = urlencode(dict(method=method, target='B39/U16269', decision='analysis_only'))
    result = document(base + '/runs?' + query)
    pf = document(base + '/preflights/' + run['preflight_id'])
    receipt = document(f'{base}/runs/{rid}/receipt?verify=true')
    item = next(a for a in receipt['artifacts'] if a['name'] == 'case_results.jsonl')
    status, raw = get(base + '/objects/' + item['sha256'], binary=True)
    if status != 200 or len(raw) != item['size'] or hashlib.sha256(raw).hexdigest() != item['sha256']:
        raise ValueError('Downloaded case file failed verification')
    cases = [json.loads(line) for line in raw.splitlines()]
    ws = '/api/research/workspace'
    old_id = 'confirm-000-02'
    manifest = document(ws + '/private/archives/b26?' + urlencode(dict(case=old_id)))
    site = manifest['rows'][0]
    block = document(ws + '/private/archives/b26/blocks/26?' + urlencode(dict(case=old_id, row=site['key'])))
    old = dict(case=manifest['caseId'], block=block['block'], position=block['position'], token_id=block['tokenId'],
               fields=sorted(block['fields']), identity_ok=(manifest['caseId'] == old_id and manifest['run'] == block['run']
                   and manifest['snapshot'] == block['snapshot'] and site['tokenId'] == block['tokenId'] and site['position'] == block['position']))
    atlas = document('/api/atlas')
    arch = dict(run=rid, parent=run['source_run_id'], filters=result['applied_filters'], hits=result['total'],
                correct_hit=any(r['id'] == rid for r in result['items']), source_in_preflight=any(
                    m['run_id'] == run['source_run_id'] for m in pf['matches']), preflight_plan_ok=pf['plan_sha256']==digest(run['plan']),
                receipt=receipt['receipt_sha256'], readback=receipt['readback_verified'], artifacts=len(receipt['artifacts']),
                evidence=receipt['evidence_status'], case_sha=item['sha256'], bytes=len(raw), cases=len(cases),
                unique_cases=len({c['case_id'] for c in cases}), families=len({c['family_id'] for c in cases}),
                case_id=cases[0]['case_id'], replay_http=get(ws+'/private/archives/phase3134-input-coordinates?'+urlencode(dict(case=cases[0]['case_id'])))[0])
    report = dict(scope='Read-only production operations audit. No new scientific measurements.', start=started,
                  health=document('/api/health')['version'], inventory=totals, history=document(base+'/history?limit=1')['total'],
                  public_replays=len(document(ws+'/catalog')['archives']), private_replays=len(document(ws+'/private/catalog')['archives']),
                  b26=old, b39=arch, atlas=dict(schema=atlas['schema'], scope=atlas.get('evidence_scope'), sources=len(atlas['sources']),
                      graphs=len(atlas['graphs']), reasons=dict(Counter(str(s.get('reason','')) for s in atlas['sources']))),
                  end=datetime.now().astimezone().isoformat(timespec='seconds'))
    save(destination, report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
