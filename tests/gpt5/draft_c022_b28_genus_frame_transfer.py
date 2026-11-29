"""Audit and freeze a same-species, same-length C022 transfer proposal without a forward pass."""

from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
import json
import mmap
from pathlib import Path
import re
import sys
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from audit_fleet_lockbox_material import (
    BINOMIAL, INPUT_FIELDS, OPEN_SPLITS, SEALED_SPLITS, SOURCE, actual_prompt_records,
    build_audit, candidates_for_path, normalized,
)
from c022_b28_b38_preflight import check_sealed
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from prepare_fleet_lockbox_revision import candidate_item
from prepare_fleet_work_unit_approval import COLOUR_ROOT, RESULT
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import digest, file_sha
from verify_c022_center_online import CENTER, ROOT, TOKEN_FILE, Center, check_center


OUT = RESULT / 'c022_b28_genus_frame_transfer_v1'
OLD = RESULT / 'c022_goodfire_b20_residual_a1'
NEW = RESULT / 'c022_goodfire_b28_b38_decomposition_v1'
PARENT = RESULT / 'c022_goodfire_b28_cohort_frame_v1'
FLEET = RESULT / 'fleet_work_unit_approval_v1'
SEED = 'c022-b28-b38-genus-frame-transfer-v1'
SNAPSHOT = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce'
TOKENIZER_SHA = 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
CALIBRATION_N, HOLDOUT_N = 40, 96
RANGE = range(55, 60)
FAMILY_PREFIX = 'taxon-genus:'
# Match only the explicit exclusion fields in the sealed panels. No questions,
# referenced answers, species names, or text fields are parsed from these files.
RESERVED = {
    FLEET / 'lockbox-revision-v3/exposure-audit.private.json': b'genera',
    OLD / 'new-panel-proposal/proposed-questions.private.json': b'audited_genera',
    NEW / 'independent-proposal/proposed-questions.private.json': b'audited_genera',
}
OPEN_JSON = (
    OLD / 'successor-execution/calibration-resume/questions.json',
    NEW / 'independent-execution/calibration/questions.json',
    FLEET / 'c022-authorized/private-lockbox-v3-final/discovery-panels.private.json',
)
STATUS = re.compile(rb'"split"\s*:\s*"([a-z_-]+)"', flags=re.I)
SEALED_FLAG = re.compile(rb'"sealed"\s*:\s*true', flags=re.I)
START = datetime.now(ZoneInfo('America/Chicago'))


def progress(message):
    now = datetime.now(ZoneInfo('America/Chicago'))
    line = f'{now.isoformat(timespec="seconds")} 已用 {(now-START).total_seconds():.1f}s {message}'
    print(line, flush=True)
    with (OUT / 'preparation.log').open('a', encoding='utf-8') as log:
        print(line, flush=True, file=log)


def center_review():
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, '1.0.53')
    check_sealed(center)
    center.request('/api/test-archive/runs/c022-goodfire-b28-real-gu-120-v1-independent', expected=404)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    previous = read(PARENT / 'readback.json')
    route = '/runs/' + previous['run_id']
    receipt = archive.request(route + '/receipt?verify=true')
    if (receipt['archive_state'] != 'server_verified' or not receipt['readback_verified']
            or receipt['receipt_sha256'] != previous['receipt_sha256']):
        raise ValueError('Phase 3596 archive identity differs')
    source = archive.request(route)
    requests = (('snapshot_KN', {'snapshot': SNAPSHOT, 'domain': 'KN'}),
                ('target', {'target': 'B39/U5605'}), ('B28', {'q': 'B28'}),
                ('same_genus_length', {'q': '同属 同长'}), ('frame_transfer', {'q': '跨句式'}))
    used, queries = set(), []
    for label, params in requests:
        records = []
        for offset in range(0, 6000, 200):
            page = archive.request('/runs?' + urlencode(params | {'limit': 200, 'offset': offset}))
            rows = page.get('items', page.get('runs', []))
            records.extend({'id': row['id'], 'title': row['plan']['title'], 'state': row['state'],
                            'method': row['plan']['analysis']['method_version']} for row in rows)
            used.update(f.removeprefix(FAMILY_PREFIX) for row in rows for f in row['plan']['family_ids']
                        if f.startswith(FAMILY_PREFIX))
            if len(records) >= page['total']:
                break
            if not rows:
                raise ValueError('archive query ended early')
        if len({row['id'] for row in records}) != page['total']:
            raise ValueError('incomplete registered-record coverage')
        queries.append({'label': label, 'filters': params, 'total': page['total'], 'records': records})
    center_metadata = {'queries': queries, 'indexed_genus_exclusions': sorted(used),
                       'source_receipt_sha256': receipt['receipt_sha256'],
                       'source_plan': {key: source['plan'][key] for key in ('acquisition', 'dataset')},
                       'external_participation': False, 'confirmations_registered': False,
                       'scope': 'registered metadata only; no sealed input or result lookup'}
    save(OUT / 'center-dedup.private.json', center_metadata)
    progress('中心查重完成 ' + ', '.join(f"{p['label']}={p['total']}" for p in queries))


def exclusions(center_data):
    used = set(center_data['indexed_genus_exclusions'])
    counts = {}
    for path, field in RESERVED.items():
        field_array = re.compile(rb'"' + field + rb'"\s*:\s*(\[\s*"[a-z]+"(?:\s*,\s*"[a-z]+")*\s*\])')
        with path.open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as file:
            names = {name for match in field_array.finditer(file) for name in json.loads(match.group(1))}
        if not names:
            raise ValueError('reserved genus metadata missing')
        used.update(names)
        counts[path.parent.name] = len(names)
    open_inputs = []
    for path in OPEN_JSON:
        data = read(path)
        rows = data if isinstance(data, list) else [row for group in data.values() for row in group]
        open_inputs.extend(row['taxon'] for row in rows)
        used.update(normalized(row['taxon']).split()[0] for row in rows)
        used.update(name for row in rows for name in row.get('audited_genera', []))
    return used, counts, open_inputs


def open_exposure(entries, open_inputs):
    by_head = defaultdict(dict)
    for identity in entries:
        names = set(identity['scientific'] + identity['common'] + identity['genera'])
        for name in names:
            first, *tail = name.split()
            by_head[first].setdefault(tuple(tail), set()).add(identity['canonical_ioc'].split()[0])

    hits = {}

    def search(text, path, line):
        words = normalized(text).split()
        for i, word in enumerate(words):
            for tail, genera in by_head.get(word, {}).items():
                if tuple(words[i+1:i+1+len(tail)]) == tail:
                    for genus in genera:
                        hits.setdefault(genus, [path, line, ' '.join((word, *tail))])

    archive_rows, missing = actual_prompt_records()
    if missing:
        raise ValueError(f'{len(missing)} prior open archive inputs failed integrity checks')
    for i, taxon in enumerate(open_inputs):
        search(taxon, 'prior_open_C022_inputs', i+1)
    local = {p for p in RESULT.rglob('questions.jsonl') if candidates_for_path(p)}
    local.update(path for path in archive_rows if candidates_for_path(path) or path.parent.parent.name == 'routine-work')
    coverage = []
    for path in sorted(local):
        valid, _ = archive_rows.get(path, (None, None))
        name = path.relative_to(ROOT).as_posix()
        count = 0
        with path.open('rb') as stream:
            for line, raw in enumerate(stream, 1):
                split = STATUS.search(raw)
                mode = split.group(1).decode('ascii').casefold() if split else ''
                if mode in SEALED_SPLITS or SEALED_FLAG.search(raw) or (valid is None and mode not in OPEN_SPLITS):
                    continue
                try:
                    row = json.loads(raw.decode('utf-8-sig'))
                except (UnicodeError, ValueError):
                    continue
                if not isinstance(row, dict) or row.get('sealed') is True:
                    continue
                if valid is not None and row.get('case_id') not in valid:
                    continue
                search(' '.join(row[k] for k in INPUT_FIELDS if isinstance(row.get(k), str)), name, line)
                count += 1
        if count:
            coverage.append({'path': name, 'eligible_rows': count})
    for profile, filename in (('gpt5', 'GPT5'), ('glm5', 'GLM5'), ('claude', 'CLAUDE')):
        path = ROOT / f'research/{profile}/docs/AGI_{filename}_MEMO.md'
        if path.is_file():
            name = path.relative_to(ROOT).as_posix()
            with path.open(encoding='utf-8-sig') as stream:
                for i, line in enumerate(stream, 1):
                    search(line, name, i)
            coverage.append({'path': name, 'sha256': file_sha(path), 'eligible_rows': i})
    return hits, coverage


def paired_candidates(center_data):
    used, reserved_counts, old_names = exclusions(center_data)
    model_dir = ROOT / 'models/hf/Qwen3-14B'
    if file_sha(model_dir / 'tokenizer.json') != TOKENIZER_SHA:
        raise ValueError('Qwen3-14B tokenizer snapshot changed')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    datafile = SOURCE / 'ebird.csv'
    inventory = {}
    with datafile.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            name = normalized(row['SCIENTIFIC_NAME'])
            if (row['CATEGORY'] == 'species' and not row['EXTINCT'] and row['ORDER'] and row['FAMILY_SCI_NAME']
                    and BINOMIAL.fullmatch(name)):
                inventory.setdefault(name, (row['ORDER'], row['FAMILY_SCI_NAME']))
    names = sorted(inventory)
    items = [candidate_item('goodfire', name.capitalize()) for name in names]
    identities = build_audit({'goodfire': items, 'colour-memory': []})
    # Keep only known, single-genus aliases for an unambiguous independent capacity count.
    pairs, status, lengths_all, length_deltas = [], Counter(), Counter(), Counter()
    last_id = read(OPEN_JSON[0])[0]['last_input_token_id']
    for group in range(0, len(items), 256):
        batch, identity_batch = items[group:group+256], identities[group:group+256]
        field = [f'An adult specimen of {item["taxon"]} is described in a published field guide. '
                 'The observer is identifying a visible property of the upperparts of this bird. '
                 'The main visible hue of the adult upperpart plumage is' for item in batch]
        texts = [text for item, alternate in zip(batch, field, strict=True) for text in (item['text'], alternate)]
        ids = tokenizer.apply_chat_template([[{'role': 'user', 'content': text}] for text in texts], tokenize=True,
                                            add_generation_prompt=True, enable_thinking=False, return_dict=False)
        for i, (item, audit) in enumerate(zip(batch, identity_batch, strict=True)):
            a, b = ids[2*i:2*i+2]
            length_deltas[len(a)-len(b)] += 1
            if len(a) != len(b) or a[-1] != last_id or b[-1] != last_id:
                status['original_frames_unmatched'] += 1
                continue
            lengths_all[len(a)] += 1
            if len(a) not in RANGE:
                status['outside_frozen_55_to_59'] += 1
                continue
            genus, epithet = audit['input_taxon'].split()
            if COLOUR_ROOT.search(epithet):
                status['possible_colour_root'] += 1
                continue
            if (not audit['canonical_ioc'] or audit['genera'] != [genus] or audit['concept_change']
                    or audit['possible_broader_aliases'] or audit['canonical_ioc'].split()[0] != genus):
                status['ambiguous_alias_or_taxonomy'] += 1
                continue
            if genus in used:
                status['prior_or_reserved_genus'] += 1
                continue
            taxon_key = audit['input_taxon']
            taxon_order, taxon_family = inventory[taxon_key]
            pairs.append((audit, {'genus': genus, 'taxon': item['taxon'], 'canonical_ioc': audit['canonical_ioc'],
                                  'taxonomy_family': taxon_family, 'taxonomy_order': taxon_order, 'n_tokens': len(a),
                                  'position': len(a)-1, 'last_input_token_id': last_id,
                                  'frames': {'museum': {'text': item['text'], 'input_ids': a},
                                             'field': {'text': field[i], 'input_ids': b}}}))
        if group % 2048 == 0:
            progress(f'原句式分词核对 {group+len(batch)}/{len(items)}')
    hits, coverage = open_exposure([a for a, _ in pairs], old_names)
    eligible = {}
    for _, row in sorted(pairs, key=lambda entry: sha256(f'{SEED}:representative:{entry[1]["taxon"]}'.encode()).digest()):
        if row['genus'] in hits:
            status['prior_open_text_or_memo'] += 1
        else:
            eligible.setdefault(row['genus'], row)
    table = Counter(row['n_tokens'] for row in eligible.values())
    counts = {'input_species': len(items), 'same_ids_at_readout_and_equal_length_species_before_exclusions': sum(lengths_all.values()),
              'original_length_delta_species': dict(length_deltas), 'matched_species_by_length_before_exclusions': dict(lengths_all),
              'mutually_exclusive_species_reasons': dict(status), 'eligible_species': len(items)-sum(status.values()),
              'eligible_unique_genera': len(eligible), 'available_by_token_length': dict(table),
              'indexed_or_reserved_genera': len(used), 'reserved_genus_counts_metadata_only': reserved_counts,
              'local_prior_genus_hit_count': len(hits), 'open_history_checked': coverage,
              'source_sha256': {p.name: file_sha(p) for p in (datafile, SOURCE / 'ioc-crosswalk.xlsx', SOURCE / 'ioc-multilingual.xlsx')},
              'frozen_tokenizer_sha256': TOKENIZER_SHA, 'model_forwards': 0}
    save(OUT / 'capacity-audit.private.json', counts)
    save(OUT / 'eligible-genus-pairs.private.json', sorted(eligible.values(), key=lambda r: r['genus']))
    progress(f'容量核验 {len(items)}/{len(items)}，合格独立属 {len(eligible)}')


def select_roster():
    pool = read(OUT / 'eligible-genus-pairs.private.json')
    groups = defaultdict(list)
    for row in pool:
        groups[row['n_tokens']].append(row)
    calibration = {55: 6, 56: 10, 57: 12, 58: 8, 59: 4}
    holdout = {55: 14, 56: 24, 57: 29, 58: 19, 59: 10}
    if any(len(groups[n]) < calibration[n] + holdout[n] for n in RANGE):
        raise ValueError('the proposed quotas lack material; do not lower the gate')
    selected = []
    family_count = Counter()
    order_count = Counter()
    for split, quota in [('calibration', calibration), ('independent', holdout)]:
        for length in RANGE:
            group = sorted(groups[length], key=lambda r: sha256(f'{SEED}:{split}:{r["genus"]}'.encode()).digest())
            chosen = []
            for row in group:
                if family_count[split, row['taxonomy_family']] >= 7 or order_count[split, row['taxonomy_order']] >= 36:
                    continue
                family_count[split, row['taxonomy_family']] += 1
                order_count[split, row['taxonomy_order']] += 1
                chosen.append(row)
                if len(chosen) == quota[length]:
                    break
            if len(chosen) != quota[length]:
                raise ValueError('taxonomic breadth limits do not leave a complete roster')
            selected.extend(row | {'split': split, 'family_id': FAMILY_PREFIX + row['genus']} for row in chosen)
            taken = {r['genus'] for r in chosen}
            groups[length] = [r for r in groups[length] if r['genus'] not in taken]
    assert len({r['genus'] for r in selected}) == len(selected) == CALIBRATION_N + HOLDOUT_N
    for row in selected:
        for frame, record in row['frames'].items():
            record['input_ids_sha256'] = digest(record['input_ids'])
            record['item_id'] = 'paired-' + sha256(f'{SEED}:{row["genus"]}:{frame}'.encode()).hexdigest()[:18]
    save(OUT / 'proposed-genus-roster.private.json', selected)
    save(OUT / 'roster-summary.json', {'genera_by_split': dict(Counter(r['split'] for r in selected)),
        'paired_token_length_quotas': {'calibration': calibration, 'independent': holdout},
        'taxonomy_families_by_split': {stage: len({r['taxonomy_family'] for r in selected if r['split'] == stage})
                                       for stage in ('calibration', 'independent')},
        'taxonomy_orders_by_split': {stage: len({r['taxonomy_order'] for r in selected if r['split'] == stage})
                                      for stage in ('calibration', 'independent')},
        'roster_sha256': file_sha(OUT / 'proposed-genus-roster.private.json'), 'model_forwards': 0})
    progress(f'待审批材料已冻结，{len(selected)}/{CALIBRATION_N+HOLDOUT_N} 属，各两题')


if __name__ == '__main__':
    checked_dir(OUT, 128*2**20, operation='C022 同属双句式方案材料审计')
    if sys.argv[1:] == ['center']:
        center_review()
    elif sys.argv[1:] == ['panel']:
        paired_candidates(read(OUT / 'center-dedup.private.json'))
        select_roster()
    else:
        raise SystemExit('argument required: center or panel')
