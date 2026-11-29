"""Check the final private candidate roster against center metadata and bind the approval draft."""

from collections import Counter
from urllib.parse import urlencode

from c022_b20_residual_preflight import OUTPUT
from preflight_c022_lockbox_v3 import approved_plan
from verify_c022_center_online import CENTER, TOKEN_FILE, Center, check_center
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import file_sha


def main():
    directory = OUTPUT / 'new-panel-proposal'
    questions = directory / 'proposed-questions.private.json'
    doc = read(questions)
    material = read(directory / 'panel-audit.private.json')
    assert file_sha(questions) == material['questions_sha256']
    assert len(doc) == 96 and len({r['family_id'] for r in doc}) == 96
    for split, count in (('calibration', 16), ('confirm', 32)):
        museum = Counter(r['n_tokens'] for r in doc if r['split'] == split and r['frame'] == 'museum')
        field = Counter(r['n_tokens'] for r in doc if r['split'] == split and r['frame'] == 'field')
        assert museum == field and sum(museum.values()) == count
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, '1.0.53')
    archive = Client(CENTER, token_file=TOKEN_FILE)
    model = approved_plan()
    check = ('C022-v3-goodfire', 'C022-v3-colour-memory')
    assert not any(row['heldout_set'] in check for row in center.request('/api/fleet/heldout')['heldout'])
    known = {case['family_id'] for case in doc} | {'taxon-genus:' + name for case in doc for name in case['audited_genera']}
    seen, conflicts = set(), []
    offset = 0
    while True:
        query = {'snapshot': model['model_snapshot'], 'domain': 'KN', 'limit': 200, 'offset': offset}
        page = archive.request('/runs?' + urlencode(query))
        records = page.get('runs', page.get('items', []))
        for run in records:
            seen.add(run['id'])
            overlap = known & set(run['plan']['family_ids'])
            if overlap:
                conflicts.append({'run_id': run['id'], 'overlap': sorted(overlap)})
        offset += len(records)
        if offset >= page['total']:
            break
        if not records or offset > 5000:
            raise ValueError('protected archive metadata scan incomplete')
    assert len(seen) == page['total']
    official = directory / 'formal-family-dedup.private.json'
    save(official, {'scope': 'same snapshot KN records, exact registered family IDs plus reviewed genus aliases',
                    'records_compared': len(seen), 'conflicts': conflicts, 'question_sha256': file_sha(questions),
                    'new_run_registered': False, 'external_participation': False})
    if conflicts:
        raise ValueError('a proposed family is already in the center archive')
    proposal = {'state': 'pending_researcher_approval', 'source_analysis_receipt_sha256':
                read(OUTPUT / 'authority-readback.json')['archive_receipt_sha256'],
                'proposed_questions_sha256': file_sha(questions), 'official_dedup_sha256': file_sha(official),
                'approval_document_sha256': file_sha(OUTPUT / '新题族方案-待审批.md'),
                'tokenizer_sha256': model['tokenizer_sha256'], 'model_snapshot': model['model_snapshot'],
                'primary_boundary': 'B38 post-block residual, last actual input', 'target': 'B39/U5605',
                'calibration_families': 32, 'confirmation_families': 64,
                'gpu_seconds': {'calibration': 480, 'confirmation_if_passed': 960, 'total': 1440},
                'v3_lockboxes_unchanged': True, 'external_participation': False, 'gpu_runs': 0}
    save(directory / 'approval-draft.json', proposal)
    print(f'Check complete: {len(seen)} center records, zero family conflicts, equal lengths per split, GPU request pending.', flush=True)


if __name__ == '__main__':
    main()
