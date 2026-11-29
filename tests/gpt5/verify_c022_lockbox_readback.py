"""Verify privacy and completed original-field evidence for the approved C022 stages."""

import argparse
from urllib.parse import quote

import numpy as np

from preflight_c022_lockbox_v3 import EXECUTION, approved_plan
from verify_c022_center_online import CENTER, TOKEN_FILE, Center, check_center, scan_public_pack
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import file_sha


def verify_fields(directory, lane, rows):
    files = sorted(directory.glob('native-batch-*.npz'))
    offset = 0
    for path in files:
        with np.load(path, allow_pickle=False) as raw:
            bits = raw['b20_last_residual_bf16']
            residual = (bits.astype(np.uint32) << 16).view(np.float32)
            rms = np.sqrt(np.square(residual).mean(-1))
            batch = rows[offset:offset + len(bits)]
            assert np.allclose(rms, [row['features']['b20_last_input_rms'] for row in batch], rtol=2e-6, atol=2e-7)
            if lane == 'colour-memory':
                palette = read(directory / 'palette.json')
                logits = (raw['first_logits_bf16'].astype(np.uint32) << 16).view(np.float32)
                for row, values in zip(batch, logits, strict=True):
                    good = [i for colour in row['reference_classes'] for i in palette[colour]]
                    other = [i for colour in palette if colour not in row['reference_classes'] for i in palette[colour]]
                    difference = float(np.max(values[good])) - float(np.max(values[other]))
                    assert difference == row['truth'] and (difference > 0) == row['colour_correct']
                    assert int(np.argmax(values)) == row['top_token_id']
            else:
                b39 = raw['b39_activation_bf16']
                unit_column = 5605 if b39.shape[1] == 17408 else 0
                assert b39[:, unit_column].tolist() == [row['target_bf16_bits'] for row in batch]
        offset += len(bits)
    assert offset == len(rows)
    return offset


def main(report_name='private-archive-acceptance.json'):
    approved_plan()
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, '1.0.53')
    client = Client(CENTER, token_file=TOKEN_FILE)
    protected = set()
    records = []
    for directory in sorted(EXECUTION.iterdir()):
        if not (directory / 'stage-status.json').is_file():
            continue
        outcome = read(directory / 'stage-status.json')
        run_id = outcome['run_id']
        remote_path = '/runs/' + run_id
        receipt = client.request(remote_path + '/receipt?verify=true')
        local = read(directory / 'server-receipt.json')
        assert receipt['receipt_sha256'] == local['receipt_sha256'] and receipt['readback_verified']
        center.request('/api/test-archive' + remote_path, public=True, expected=401)
        center.request('/api/test-archive' + remote_path + '/receipt?verify=true', public=True, expected=401)
        fields_path = directory / 'case_results.json'
        selection = read(directory / 'protocol.json')['analysis']['selection']
        n = verify_fields(directory, selection['lane'], read(fields_path)) if fields_path.is_file() else 0
        for row in receipt['artifacts']:
            if row['availability'] != 'uploaded':
                continue
            assert row['sha256'] == file_sha(directory / row['name'])
            if row['role'] in ('questions', 'native_field'):
                center.request('/api/test-archive/objects/' + row['sha256'], public=True, expected=401)
                protected.add(row['sha256'].encode())
        protected.update((run_id.encode(), receipt['receipt_sha256'].encode()))
        records.append({**outcome, 'archive_state': receipt['archive_state'], 'native_rows_recomputed': n,
                        'receipt_sha256': receipt['receipt_sha256'], 'missing_core_roles': receipt['missing_core_roles'],
                        'technical_readback': True, 'anonymous_archive_status': 401})
    if not records:
        raise ValueError('no private C022 stages found')
    scans = [scan_public_pack(center, '/api/platform/datapack', protected, must_exist=True)]
    for tm in ('TM-FLEET-GOODFIRE-B39-V1', 'TM-FLEET-COLOUR-B20-LATE-V-V1'):
        path = '/api/platform/datapack/extra/' + quote('tm:' + tm, safe='')
        center.request(path, public=True, raw=True, expected=404)
        scans.append({'path': path, 'status': 404})
    assert center.request('/api/fleet/state', public=True)['external_participation'] is False
    save(EXECUTION / report_name, {'records': records, 'public_pack_checks': scans,
         'external_participation': False, 'total_gpu_seconds': round(sum(row['gpu_seconds'] for row in records), 2)})
    print('Private C022 archives read back. Confirmed anonymous restrictions and exact BF16 target reconstruction.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--goodfire-retry', action='store_true')
    args = parser.parse_args()
    main('private-archive-acceptance-pread-retry.json' if args.goodfire_retry else 'private-archive-acceptance.json')
