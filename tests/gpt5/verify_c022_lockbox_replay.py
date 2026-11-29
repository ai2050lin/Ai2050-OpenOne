"""Verify the two approved discovery replay cards from their private origin fields."""

from attach_c022_replay import replay_colour, replay_goodfire
from preflight_c022_lockbox_v3 import EXECUTION, approved_plan
from verify_c022_center_online import CENTER, OUT, TOKEN_FILE, Center, check_center, inspect_archive
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import file_sha


def main():
    approved_plan()
    center = Center(CENTER, TOKEN_FILE)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    check_center(center, '1.0.53')
    output = EXECUTION / 'discovery-replay-acceptance'
    audited = {row['lane']: row for row in read(OUT / 'c022-audit-receipt.json')['checks']}
    entries = []
    cards = []
    for lane, restore, files in (
        ('goodfire', replay_goodfire, ('questions.json', 'case_results.json', 'reference-fields.npz')),
        ('colour-memory', replay_colour, ('questions.jsonl', 'case_results.json', 'reference-fields.npz',
                                          'site-controls.jsonl', 'failed-site-sample.npz')),
    ):
        folder = OUT / 'executed' / lane
        card, = read(folder / 'private-cards.json')
        current = audited[lane]
        assert card['task_id'] == current['replay_card_id'] and card['bound_receipt_sha256'] == current['archive_receipt_sha256']
        assert center.request('/api/fleet/results/' + current['result_sha'] + '/fact')['audit_status'] == 'passed'
        center.request('/api/results/' + current['result_sha'], public=True, expected=404)
        proof = inspect_archive(center, card)
        receipt = archive.request('/runs/' + card['run_id'] + '/receipt?verify=true')
        index = {row['name']: row['sha256'] for row in receipt['artifacts']}
        assert all(file_sha(folder / 'retained' / name) == index[name] for name in files)
        case, points, missing = restore(folder / 'retained')
        assert card['case_id'] == case['case_id'] and card['token_ids'] == case['input_ids']
        assert card['raw_points'] == points and card['missing'] == missing
        entries.append(proof | {'lane': lane, 'tokens': len(case['input_ids']), 'exact_original_points': len(points),
                               'capture_step': 'last input or earlier, before the first generated token'})
        cards.append(card)
    save(output / 'private-cards.json', cards)
    save(output / 'archive-replay-readback.json', {'external_participation': False, 'verified': entries})
    print('Both formally audited discovery cards have exact original token and BF16 point correspondence.', flush=True)


if __name__ == '__main__':
    main()
