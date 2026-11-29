"""Freeze the C022 v3 approval packet without running a model or contacting the center."""

import csv
import re
from collections import defaultdict

from prepare_fleet_lockbox_revision import DRAFT, LANES, ORIGINAL, candidate_item, reserve_items
from prepare_fleet_work_unit_approval import OUT, ROOT, SNAPSHOT, TOKENIZER, checked_dir, read, save, sha
from shared.dist_protocol.test_archive import digest
from c022_lockbox_native import DISCOVERY_COUNTS, DISCOVERY_RHO, MARGIN, MIN_SCORE, N_MATCHED, SEED


DESTINATION = OUT / 'c022-authorized/private-lockbox-v3-final'
APPROVAL = OUT / 'c022-authorized/approval-decision.private.json'
RECEIPT = OUT / 'c022-authorized/online-1.0.53/c022-audit-receipt.json'
MATERIAL_MANIFEST_SHA = '6b4582161f2f669f268240b660de2534c28b817dd736668a19ebce5ba3f3fc91'


def reserve_panels(audit, panels):
    eligible = {row['item_id'] for row in audit['excluded_rows'] if row['reason'] == 'eligible_unused_reserve'}
    identities = {row['item_id']: row for row in audit['reviewed_rows']}
    used = {genus for items in panels.values() for item in items for genus in identities[item['item_id']]['genera']}
    old = read(ORIGINAL / 'goodfire.items.json') + read(ORIGINAL / 'colour-memory.items.json')
    goodfire = {row['item_id']: row for row in old + reserve_items(old)}
    colour = {}
    with (DRAFT / 'atlas-review.tsv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            item = candidate_item('colour-memory', row['taxon'], sex=row['sex'], phase=row['phase'], patch=row['patch'])
            colour[item['item_id']] = (item, row)
    sources = defaultdict(list)
    for row in read(DRAFT / 'atlas-source-index.json')['inventory_read_records']:
        sources[row['taxon']].append(row)
    selected = {lane: [] for lane in LANES}
    refs = []
    for key in sorted(eligible):
        row = identities[key]
        genera = set(row['genera'])
        if genera & used:
            continue
        if not genera or not row['canonical_ioc']:
            raise ValueError('eligible reserve lacks a reviewed taxon or alias')
        used.update(genera)
        lane = row['lane']
        if lane == 'goodfire':
            case = goodfire[key]
        else:
            case, reference = colour[key]
            candidates = sources[reference['taxon']]
            answers = reference['colour'].split(',')
            if not candidates or any(re.search(r'\b' + re.escape(word) + r'\b', case['text'], re.I) for word in answers):
                raise ValueError('colour discovery case lacks its source inventory or leaks the answer')
            refs.append({'item_id': key, 'taxon': reference['taxon'], 'sex': reference['sex'],
                         'plumage_phase': reference['phase'], 'part': reference['patch'],
                         'acceptable_colour_words': answers, 'anchors': reference['anchors'].split('|'),
                         'expected_source_candidates': candidates})
        selected[lane].append(case | {'family_id': 'taxon-genus:' + row['canonical_ioc'].split()[0]})
    if {lane: len(items) for lane, items in selected.items()} != DISCOVERY_COUNTS:
        raise ValueError('independent discovery reserve counts changed')
    return selected, refs


def main():
    manifest = DRAFT / 'delivery-manifest.json'
    if sha(manifest) != MATERIAL_MANIFEST_SHA or any(sha(DRAFT / name) != expected
                                                     for name, expected in read(manifest)['sha256'].items()):
        raise ValueError('the approved v3 material bytes do not match')
    audited = read(RECEIPT)
    if (audited['external_participation'] is not False
            or {r['lane'] for r in audited['checks'] if r['online_audit_status'] == 'passed'} != set(LANES)):
        raise ValueError('both formal discovery audits and a closed center are required')
    panels = {lane: read(DRAFT / (lane + '.items.json')) for lane in LANES}
    token_check = read(DRAFT / 'tokenizer-check.private.json')
    if token_check['tokenizer_sha256'] != TOKENIZER or any(
        len(panels[lane]) != 48 or len({row['family_id'] for row in panels[lane]}) != 48
        or [r['item_id'] for r in panels[lane]] != [r['item_id'] for r in token_check['prompts'][lane]]
        or any(not 1 <= r['n_tokens'] <= 80 for r in token_check['prompts'][lane]) for lane in LANES
    ):
        raise ValueError('frozen B panels have incompatible family or token manifests')
    selected, refs = reserve_panels(read(DRAFT / 'exposure-audit.private.json'), panels)

    from transformers import AutoTokenizer

    model_dir = ROOT / 'models/hf/Qwen3-14B'
    if sha(model_dir / 'tokenizer.json') != TOKENIZER:
        raise ValueError('local tokenizer does not match the v3 snapshot')
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    for items in selected.values():
        for item in items:
            ids = tokenizer.apply_chat_template([{'role': 'user', 'content': item['text']}], tokenize=True,
                                                add_generation_prompt=True, enable_thinking=False, return_dict=False)
            if not 1 <= len(ids) <= 80 or not all(type(token) is int for token in ids):
                raise ValueError('discovery prompt exceeds the frozen acquisition layout')
            item.update(n_tokens=len(ids), last_input_token_id=ids[-1], input_ids_sha256=digest(ids))

    checked_dir(DESTINATION, 2**20, operation='冻结 C022 私有锁箱 v3 审批方案')
    discovery = DESTINATION / 'discovery-panels.private.json'
    scoring_refs = DESTINATION / 'discovery-colour-references.private.json'
    save(discovery, selected)
    save(scoring_refs, refs)
    top = ROOT / 'tests/gpt5'
    codes = (top / 'c022_lockbox_native.py', top / 'freeze_c022_lockbox_plan.py',
             top / 'compile_fleet_lockbox_v2.py', ROOT / 'deploy/fleet_checker.py',
             ROOT / 'tests/glm5/kv_bf_q14.py')
    plan = {
        'schema': 'c022_private_lockbox_approval_plan.v1', 'state': 'awaiting_researcher_approval',
        'external_participation': False, 'model_forward_performed': False, 'node_id': 'NODE-9391',
        'model_snapshot': SNAPSHOT, 'tokenizer_sha256': TOKENIZER, 'precision': 'bf16', 'backend': 'cuda',
        'materials_manifest_sha256': MATERIAL_MANIFEST_SHA, 'historical_material_approval_sha256': sha(APPROVAL),
        'discovery_audit_receipt_sha256': sha(RECEIPT),
        'material_hashes': read(manifest)['sha256'],
        'discovery_material_sha256': sha(discovery), 'discovery_colour_references_sha256': sha(scoring_refs),
        'code_sha256': {path.relative_to(ROOT).as_posix(): sha(path) for path in codes},
        'capture': {'padded_length': 80, 'batch_size': 8, 'padding': 'left', 'pad_final_batch_with_cases': False,
                    'thinking': False, 'sampling': False, 'boundary': token_check['capture_boundary'],
                    'prediction_features': {'token_length': {'kind': 'text'},
                                            'b20_last_input_rms': {'kind': 'upstream', 'layer': 20}},
                    'b20_boundary': 'post-block-20 residual, last true input; fp32 RMS on native BF16 vector'},
        'gpu_budget_seconds': {'discovery_per_lane': 600, 'lockbox_per_lane': 1200, 'total': 3600,
                               'serial': True, 'automatic_retries': 0, 'transfer_between_lanes': False,
                               'charge_model_initialization': True},
        'lanes': {'goodfire': {'discovery_n': 20, 'lockbox_n': 48, 'target': 'B39/U5605',
                              'matched_controls': {'count': N_MATCHED, 'abs_activation_threshold': 1,
                                                   'max_rate_difference': .10, 'target_rms_ratio': [.8, 1.25], 'seed': SEED}},
                  'colour-memory': {'discovery_n': 10, 'lockbox_n': 48, 'target': 'native_expected_colour_margin',
                                    'min_positive_discovery': 6, 'min_positive_lockbox': 29,
                                    'palette_sha256': digest(token_check['candidate_basic_colour_first_token_ids'])}},
        'scoring': {'metric': 'spearman', 'ridge_alpha': 1, 'min_distinct_truth': 4, 'discovery_min_rho': DISCOVERY_RHO,
                    'discovery_fold': 'leave-one-genus-out', 'min_coverage': 1, 'min_score': MIN_SCORE, 'margin': MARGIN,
                    'max_submissions_per_box': 2, 'max_submissions_per_node': 1, 'initial_submissions_per_box': 1},
    }
    save(DESTINATION / 'approval-plan.json', plan)
    print(f'Frozen proposal SHA256 {sha(DESTINATION / "approval-plan.json")}; A 20 + 10; B 48 + 48; zero forwards.')


if __name__ == '__main__':
    main()
