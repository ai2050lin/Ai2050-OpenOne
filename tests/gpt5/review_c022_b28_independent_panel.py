"""Check the B28 draft against protected center history without registering a run."""

from collections import Counter
from urllib.parse import urlencode

from c022_b20_residual_preflight import OUTPUT as OLD_OUTPUT
from c022_b28_b38_preflight import OUTPUT, RUN, check_sealed
from preflight_c022_lockbox_v3 import approved_plan
from verify_c022_center_online import CENTER, TOKEN_FILE, Center, check_center
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import file_sha


def main():
    out = OUTPUT / 'independent-proposal'
    questions = out / 'proposed-questions.private.json'
    document = OUTPUT / 'B28独立验证方案-待审批.md'
    audit = read(out / 'panel-audit.private.json')
    roster = read(questions)
    assert len({r['family_id'] for r in roster}) == len(roster) == 120
    assert audit['questions_sha256'] == file_sha(questions)
    for split, count in (('calibration', 20), ('independent', 40)):
        quotas = [Counter(r['n_tokens'] for r in roster if r['split'] == split and r['frame'] == frame)
                  for frame in ('museum', 'field')]
        assert quotas[0] == quotas[1] and sum(quotas[0].values()) == count
    previous = OLD_OUTPUT / 'new-panel-proposal/proposed-questions.private.json'
    assert file_sha(previous) == audit['old_96_panel_sha256']
    old = read(previous)
    used = {r['family_id'] for r in old} | {'taxon-genus:' + g for r in old for g in r['audited_genera']}
    names = {r['family_id'] for r in roster} | {'taxon-genus:' + g for r in roster for g in r['audited_genera']}
    assert not used & names
    guardian = Center(CENTER, TOKEN_FILE)
    check_center(guardian, '1.0.53')
    check_sealed(guardian)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    lock = approved_plan()
    related, seen, offset = [], set(), 0
    while True:
        query = {'snapshot': lock['model_snapshot'], 'domain': 'KN', 'limit': 200, 'offset': offset}
        page = archive.request('/runs?' + urlencode(query))
        records = page.get('runs', page.get('items', []))
        for run in records:
            seen.add(run['id'])
            overlap = names & set(run['plan']['family_ids'])
            if overlap:
                related.append({'run_id': run['id'], 'families': sorted(overlap)})
        offset += len(records)
        if offset >= page['total']:
            break
        if not records or offset > 5000:
            raise ValueError('protected archive metadata scan incomplete')
    assert len(seen) == page['total']
    proof = out / 'formal-family-dedup.private.json'
    save(proof, {'query_scope': 'same snapshot KN records by family id and known genus alias',
                 'question_sha256': file_sha(questions), 'existing_records_checked': len(seen),
                 'conflicts': related, 'old_64_confirm_started': False, 'original_v3_boxes_opened': False,
                 'external_participation': False, 'new_experiment_registered': False})
    if related:
        raise ValueError('the proposed panel has a registered family conflict')
    receipt = archive.request('/runs/' + RUN + '/receipt?verify=true')
    assert receipt['archive_state'] == 'server_verified' and receipt['readback_verified']
    assert receipt['receipt_sha256'] == read(OUTPUT / 'readback.json')['archive_receipt_sha256']
    save(out / 'approval-draft.json', {'state': 'pending_researcher_approval', 'proposal_sha256': file_sha(document),
         'questions_sha256': file_sha(questions), 'dedup_sha256': file_sha(proof),
         'control_feasibility_sha256': file_sha(OUTPUT / 'b28-control-feasibility.private.json'),
         'source_analysis_receipt_sha256': receipt['receipt_sha256'], 'model_snapshot': lock['model_snapshot'],
         'tokenizer_sha256': lock['tokenizer_sha256'], 'target': 'B39/U5605',
         'primary': 'B28 last-position gate x value with frame, text and B28 RMS',
         'calibration_n': 40, 'independent_n': 80, 'original_v3_boxes_opened': False,
         'old_64_confirm_started': False, 'external_participation': False,
         'gpu_seconds': {'calibration': 480, 'independent_if_passed': 960, 'total': 1440}})
    print(f'Protected roster ready for review: 120 genera, {len(seen)} records checked, no overlap or new model run.', flush=True)


if __name__ == '__main__':
    main()
