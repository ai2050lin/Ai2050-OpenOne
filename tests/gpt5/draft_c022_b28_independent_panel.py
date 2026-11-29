"""Build a fresh, length-matched 40+80-genus proposal without running a model."""

from collections import Counter
import csv
from hashlib import sha256

from audit_fleet_lockbox_material import SOURCE, build_audit, exposure, normalized
from c022_b20_residual_preflight import OUTPUT as OLD_OUTPUT, RAW as FIRST_DISCOVERY
from c022_b28_b38_preflight import OUTPUT, RAW
from draft_c022_b20_successor_panel import BINOMIAL
from preflight_c022_lockbox_v3 import FROZEN, MATERIALS, approved_plan
from prepare_fleet_lockbox_revision import candidate_item, clean
from prepare_fleet_work_unit_approval import COLOUR_ROOT, ROOT, checked_dir, read, save, sha
from shared.dist_protocol.test_archive import digest


SEED = 'c022-b28-independent-gu-120-v1'
QUOTA_PER_FRAME = {55: 3, 56: 5, 57: 6, 58: 4, 59: 2}


def draft():
    plan = approved_plan()
    directory = checked_dir(OUTPUT / 'independent-proposal', 64*2**20, operation='B28 新独立家族拟审材料')
    reserved = {g for r in read(MATERIALS / 'exposure-audit.private.json')['reviewed_rows'] for g in r['genera']}
    old_panel = OLD_OUTPUT / 'new-panel-proposal/proposed-questions.private.json'
    old_gu = read(old_panel)
    # Only aliases and family identifiers from the old proposal enter the exclusion set.
    old_gu_genera = {g for r in old_gu for g in r['audited_genera']}
    seen_names = read(RAW / 'questions.json') + read(FIRST_DISCOVERY / 'questions.json')
    seen_names += [r for rows in read(FROZEN / 'discovery-panels.private.json').values() for r in rows]
    used = reserved | old_gu_genera | {r['taxon'].casefold().split()[0] for r in seen_names}
    excluded_namespace = digest(sorted(used))
    with (SOURCE / 'ebird.csv').open(encoding='utf-8-sig', newline='') as stream:
        inventory = {normalized(r['SCIENTIFIC_NAME']): (r['ORDER'], r['FAMILY_SCI_NAME'])
                     for r in csv.DictReader(stream) if r['CATEGORY'] == 'species' and not r['EXTINCT']
                     and r['ORDER'] and r['FAMILY_SCI_NAME']}
    candidates, seen = [], set()
    for name in sorted(inventory, key=lambda value: sha256(f'{SEED}:{value}'.encode()).digest()):
        if not BINOMIAL.fullmatch(name):
            continue
        genus, epithet = name.split()
        if genus in used or genus in seen or COLOUR_ROOT.search(epithet):
            continue
        seen.add(genus)
        candidates.append(candidate_item('goodfire', genus.title() + ' ' + epithet))
        if len(candidates) == 950:
            break
    identities = build_audit({'goodfire': candidates, 'colour-memory': []})
    searched, missing, _ = exposure(identities, frames={})
    if missing:
        raise ValueError('historical exposure inventory lacks required original files')

    from transformers import AutoTokenizer

    folder = ROOT / 'models/hf/Qwen3-14B'
    assert sha(folder / 'tokenizer.json') == plan['tokenizer_sha256']
    tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    last = seen_names[0]['last_input_token_id']
    selected, blocks = [], Counter()
    family_counts, orders, strata = Counter(), Counter(), Counter()
    for case, identity in zip(candidates, identities, strict=True):
        genera = set(identity['genera'])
        order, family = inventory[case['taxon'].casefold()]
        if not clean(identity) or not genera or used & genera or family_counts[family] >= 7 or orders[order] >= 60:
            blocks['taxonomy_exposure_or_balance'] += 1
            continue
        family_id = 'taxon-genus:' + identity['canonical_ioc'].split()[0]
        alt = (f'An adult specimen of {case["taxon"]} is described in a published field guide. '
               'The observer is identifying a visible property of the upperparts of this bird. '
               'The main visible hue of the adult upperpart plumage is')
        encoded = [(frame, text, tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=True,
                    add_generation_prompt=True, enable_thinking=False, return_dict=False))
                   for frame, text in (('museum', case['text']), ('field', alt))]
        placements = []
        for split, factor in (('calibration', 1), ('independent', 2)):
            for frame, text, ids in encoded:
                count = strata[split, frame, len(ids)]
                quota = factor*QUOTA_PER_FRAME.get(len(ids), 0)
                if ids[-1] == last and count < quota:
                    placements.append((count/quota, split, frame, text, ids))
        if not placements:
            blocks['no_matching_token_quota'] += 1
            continue
        _, split, frame, text, ids = min(placements)
        item_id = 'b28-' + sha256(f'{SEED}:{family_id}:{frame}'.encode()).hexdigest()[:18]
        selected.append(case | {'item_id': item_id, 'text': text, 'family_id': family_id, 'split': split, 'frame': frame,
                         'taxonomy_family': family, 'taxonomy_order': order, 'canonical_ioc': identity['canonical_ioc'],
                         'audited_genera': sorted(genera), 'n_tokens': len(ids), 'last_input_token_id': ids[-1],
                         'position': len(ids)-1, 'input_ids_sha256': digest(ids)})
        used.update(genera)
        family_counts[family] += 1
        orders[order] += 1
        strata[split, frame, len(ids)] += 1
        if len(selected) == 120:
            break
    for split, factor in (('calibration', 1), ('independent', 2)):
        for frame in ('museum', 'field'):
            assert {n: strata[split, frame, n] for n in QUOTA_PER_FRAME} == {n: factor*c for n, c in QUOTA_PER_FRAME.items()}, strata
    assert len({r['family_id'] for r in selected}) == len(selected) == 120
    path = directory / 'proposed-questions.private.json'
    save(path, selected)
    save(directory / 'panel-audit.private.json', {'state': 'draft_pending_approval', 'model_forwards': 0,
        'selection_seed': SEED, 'questions_sha256': sha(path), 'taxonomy_families': len(family_counts),
        'taxonomy_orders': len(orders), 'reviewed_candidates': len(identities), 'excluded_pre_fill': dict(blocks),
        'excluded_genera_sha256': excluded_namespace, 'old_96_panel_sha256': sha(old_panel),
        'old_confirmation_usage': 'family and alias exclusion only', 'searched_original_sources': searched,
        'strata_counts': {f'{s}/{f}/{l}': c for (s, f, l), c in strata.items()}, 'external_participation': False})
    print('Proposed 120 independent genera: 40 calibration, 80 confirmation, equal per-frame token counts.', flush=True)


if __name__ == '__main__':
    draft()
