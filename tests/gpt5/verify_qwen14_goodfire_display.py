"""Compare every shipped Goodfire layer against the original workspace API."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deploy.qwen14_mlp_pack import RUN_V2, SNAPSHOT
from deploy.storage_policy import check_write
from deploy.workspace_mlp_pack import MIDDLE_RUN, NAMESPACE
from server.workspace_mlp_atlas import STATISTICS, include_routes

MID = ROOT / 'tests/glm5/result/goodfire_middle_20261113_v2'
LATE = ROOT / 'tests/glm5/result/qwen14_client_v2/native'
API = f'/models/{SNAPSHOT}/mlp-atlas'


def verify(data_dir, out):
    app = FastAPI()
    router = APIRouter()
    include_routes(router, lambda snapshot: None)
    app.include_router(router)
    checks = []
    with TestClient(app) as client, patch.dict('os.environ', {
        'AI2050_DIST_DIR': str(data_dir), 'AI2050_NATIVE_MLP_ROOT': '', 'AI2050_QWEN14_MLP_DIR': '',
    }):
        def get(path='', status=200, **params):
            response = client.get(API+path, params=params)
            assert response.status_code == status, (path, params, response.status_code, response.text[:200])
            return response.json()

        compact = {entry['run']: entry for entry in get()['runs']}
        assert {run: entry['blocks'] for run, entry in compact.items()} == {
            MIDDLE_RUN: [27], RUN_V2: list(range(28, 40)),
        }
        legacy = {'AI2050_NATIVE_MLP_ROOT': str(MID), 'AI2050_QWEN14_MLP_DIR': str(LATE)}
        with patch.dict('os.environ', legacy):
            full = {entry['run']: entry for entry in get()['runs']}

        for run, entry in compact.items():
            manifest = json.loads((data_dir / NAMESPACE / run / 'manifest.json').read_bytes())
            assert manifest['source_revision'] == full[run]['revision']
            new = dict(run=run, revision=entry['revision'])
            old = dict(run=run, revision=full[run]['revision'])

            def compare(path, **params):
                actual = get(path, **new, **params)
                with patch.dict('os.environ', legacy):
                    expected = get(path, **old, **params)
                assert actual['revision'] == new['revision'] != expected['revision']
                assert {**actual, 'revision': expected['revision']} == expected, (run, path, params)
                return actual

            for block in entry['blocks']:
                for metric in STATISTICS:
                    assert len(compare(f'/{block}', metric=metric)['values']) == 17408
                first = compare(f'/{block}/units/0')
                last = compare(f'/{block}/units/17407')
                assert first['unit'] == 0 and last['unit'] == 17407
                for sample in (0, last['poles'][0]['sample'], last['poles'][1]['sample']):
                    assert len(compare(f'/{block}/field', sample=sample)['values']) == 17408
                checks.append(dict(run=run, block=block, width=17408, metrics=list(STATISTICS),
                                   cards=[0,17407], fields=3))
                print(f'{len(checks)}/13 B{block} metrics, cards and fields match', flush=True)

        get('/27/units/17408', status=422, run=MIDDLE_RUN, revision=compact[MIDDLE_RUN]['revision'])
        get('/26', status=422, run=MIDDLE_RUN, revision=compact[MIDDLE_RUN]['revision'])
        get('/39', status=409, run=RUN_V2, revision='0'*64)
        manifest = data_dir / NAMESPACE / RUN_V2 / 'manifest.json'
        assert sha256(manifest.read_bytes()).hexdigest() == compact[RUN_V2]['revision']
    check_write(out, operation='显示档案测试回执').write_text(
        json.dumps({'passed':True, 'checks':checks}, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    args = ArgumentParser(description=__doc__)
    args.add_argument('--data-dir', type=Path, required=True)
    args.add_argument('--out', type=Path, required=True)
    options = args.parse_args()
    verify(options.data_dir.resolve(), options.out)
