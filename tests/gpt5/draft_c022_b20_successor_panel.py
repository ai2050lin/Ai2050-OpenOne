"""Prepare a new candidate panel without reading locked answers or running a model."""

from collections import Counter
import csv
from hashlib import sha256
import re

from audit_fleet_lockbox_material import SOURCE, build_audit, exposure, normalized
from c022_b20_residual_preflight import OUTPUT, RAW
from preflight_c022_lockbox_v3 import FROZEN, MATERIALS, approved_plan
from prepare_fleet_lockbox_revision import candidate_item, clean
from prepare_fleet_work_unit_approval import COLOUR_ROOT, ROOT, checked_dir, read, save, sha
from shared.dist_protocol.test_archive import digest


SEED = 'c022-goodfire-b20-to-b39-new-genera-v1'
BINOMIAL = re.compile(r'[a-z]{3,} [a-z]{3,}')
CALIBRATION_LENGTHS = {55: 3, 56: 4, 57: 4, 58: 3, 59: 2}


def draft():
    plan = approved_plan()
    target = checked_dir(OUTPUT / 'new-panel-proposal', 64*2**20, operation='新 Goodfire 题族送审批')
    exposure_lock = read(MATERIALS / 'exposure-audit.private.json')
    reserved = {genus for row in exposure_lock['reviewed_rows'] for genus in row['genera']}
    historical = {row['taxon'].casefold().split()[0] for rows in read(FROZEN / 'discovery-panels.private.json').values()
                  for row in rows}
    used = reserved | historical | {row['taxon'].casefold().split()[0] for row in read(RAW / 'questions.json')}
    with (SOURCE / 'ebird.csv').open(encoding='utf-8-sig', newline='') as stream:
        inventory = {normalized(row['SCIENTIFIC_NAME']): (row['ORDER'], row['FAMILY_SCI_NAME'])
                     for row in csv.DictReader(stream) if row['CATEGORY'] == 'species'
                     and not row['EXTINCT'] and row['ORDER'] and row['FAMILY_SCI_NAME']}
    pool, seen = [], set()
    for name in sorted(inventory, key=lambda s: sha256(f'{SEED}:{s}'.encode()).digest()):
        if not BINOMIAL.fullmatch(name):
            continue
        genus, epithet = name.split()
        if genus in used or genus in seen or COLOUR_ROOT.search(epithet):
            continue
        seen.add(genus)
        pool.append(candidate_item('goodfire', genus.title() + ' ' + epithet))
        if len(pool) == 520:
            break
    audited = build_audit({'goodfire': pool, 'colour-memory': []})
    evidence, missing, _ = exposure(audited, frames={})
    if missing:
        raise ValueError('existing history audit has unresolved source files')

    from transformers import AutoTokenizer

    local = ROOT / 'models/hf/Qwen3-14B'
    assert sha(local / 'tokenizer.json') == plan['tokenizer_sha256']
    tokenizer = AutoTokenizer.from_pretrained(str(local), local_files_only=True, trust_remote_code=False)
    previous = read(RAW / 'questions.json')
    old_lengths = {r['n_tokens'] for r in previous}
    selected, veto = [], Counter()
    counts, orders, strata = Counter(), Counter(), Counter()
    for case, audit in zip(pool, audited, strict=True):
        genera = set(audit['genera'])
        order, family = inventory[case['taxon'].casefold()]
        if not clean(audit) or not genera or used & genera or counts[family] >= 6 or orders[order] >= 48:
            veto['identity_exposure_or_taxonomy_balance'] += 1
            continue
        family_id = 'taxon-genus:' + audit['canonical_ioc'].split()[0]
        alt = (f'An adult specimen of {case["taxon"]} is described in a published field guide. '
               'The observer is identifying a visible property of the upperparts of this bird. '
               'The main visible hue of the adult upperpart plumage is')
        encoded = [(frame, text, tokenizer.apply_chat_template(
            [{'role': 'user', 'content': text}], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False)) for frame, text in (('museum', case['text']), ('field', alt))]
        assignments = []
        for split, factor in (('calibration', 1), ('confirm', 2)):
            for frame, text, ids in encoded:
                count = strata[split, frame, len(ids)]
                quota = factor*CALIBRATION_LENGTHS.get(len(ids), 0)
                if len(ids) in old_lengths and ids[-1] == previous[0]['last_input_token_id'] and count < quota:
                    assignments.append((count/quota, split, frame, text, ids))
        if not assignments:
            veto['token_boundary_or_length'] += 1
            continue
        _, split, frame, text, ids = min(assignments)
        item_id = 'b20-' + sha256(f'{SEED}:{family_id}:{frame}'.encode()).hexdigest()[:18]
        selected.append(case | {'item_id': item_id, 'text': text, 'family_id': family_id, 'split': split, 'frame': frame,
                 'taxonomy_family': family, 'taxonomy_order': order, 'canonical_ioc': audit['canonical_ioc'],
                 'audited_genera': sorted(genera), 'input_ids_sha256': digest(ids), 'n_tokens': len(ids),
                 'last_input_token_id': ids[-1], 'position': len(ids) - 1})
        used.update(genera)
        counts[family] += 1
        orders[order] += 1
        strata[split, frame, len(ids)] += 1
        if len(selected) == 96:
            break
    groups = Counter((r['split'], r['frame']) for r in selected)
    assert groups == {('calibration', 'museum'): 16, ('calibration', 'field'): 16,
                      ('confirm', 'museum'): 32, ('confirm', 'field'): 32}, (groups, strata)
    save(target / 'proposed-questions.private.json', selected)
    save(target / 'panel-audit.private.json', {'state': 'draft_pending_approval', 'gpu_forwards': 0,
         'selection_seed': SEED, 'v3_reserved_genera_sha256': digest(sorted(reserved)),
         'historical_discovery_genera_sha256': digest(sorted(historical)), 'reviewed_candidates': len(audited),
         'filtered_before_fill': dict(veto), 'existing_sources': evidence, 'unresolved_sources': missing,
         'external_participation': False, 'questions_sha256': sha(target / 'proposed-questions.private.json'),
         'taxonomy_families': len(counts), 'taxonomy_orders': len(orders),
         'counts': {f'{s}/{f}': n for (s, f), n in groups.items()},
         'distribution': {f'{s}/{f}': dict(Counter(r['n_tokens'] for r in selected if r['split']==s and r['frame']==f))
                          for s, f in groups}})
    print('Draft: 96 audited independent genera, 32 calibration + 64 confirmation, no forward.', flush=True)


if __name__ == '__main__':
    draft()
