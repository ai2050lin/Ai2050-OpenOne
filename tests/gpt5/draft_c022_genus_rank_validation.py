"""Freeze an independent rank-reversal proposal using only approved open material."""

from collections import Counter, defaultdict
from hashlib import sha256
import mmap
from pathlib import Path
import re
from urllib.parse import urlencode

import numpy as np

from c022_genus_frame_rank_audit import OUT, PARENT, RUN, assert_sealed
from draft_c022_b28_genus_frame_transfer import SNAPSHOT, TOKENIZER_SHA
from verify_c022_center_online import CENTER, ROOT, TOKEN_FILE, Center
from deploy.test_archive_client import Client, save
from prepare_fleet_lockbox_revision import candidate_item
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


SEED = 'c022-genus-rank-validation-3599-v1'
QUOTAS = {'chunk_a': {55: 7, 56: 12, 57: 14, 58: 10, 59: 5},
          'chunk_b': {55: 7, 56: 12, 57: 15, 58: 9, 59: 5}}
GATES = {'design': '96 new genera, original same-species equal-length frame pairs, museum to field primary',
         'technical': {'paired_genera': 96, 'token_lengths': list(range(55, 60)), 'split_disjoint_by_genus': True,
                       'original_GU_and_BF16_product_check_each_question': True, 'minimum_distinct_targets_per_frame': 8},
         'rank': {'robust_gap': 'strictly larger than sum of two endpoint BF16 spacings in both frames',
                  'stable_reversal': {'rate_floor': .10, 'lower_one_sided_95_ci_above': .05},
                  'mostly_preserved': {'rate_ceiling': .05, 'upper_one_sided_95_ci_below': .10},
                  'bootstrap': {'draws': 30000, 'seed': 3599, 'unit': 'paired genus, stratified by token length'}},
         'predictors': {'A': 'positive affine product calibration fitted on 40 exposed genera',
                        'B': 'constant G/U shift applied through SiLU and multiplication, frozen on the same 40',
                        'C': 'B39 museum G/U and actual product plus offset predicted by paired B28/B38 earlier G/U, fit on same 40',
                        'D': 'C using same-token-length wrong genus early deltas, without changing the true source B39 values'},
         'specificity': {'mae_reduction_min_relative_each_vs_A_B_D': .20,
                         'one_sided_simultaneous_lower_ci_each': 1-.05/3,
                         'lower_limit_strictly_positive': True,
                         'robust_inversion_precision_min': .50, 'robust_inversion_recall_min': .50},
         'budget_seconds': {'chunk_a': 480, 'chunk_b': 480, 'total': 960},
         'blind_operating_rule': 'check technical completeness after chunk_a; no scores or fitting until both chunks are sealed',
         'no_causal_claim': True, 'no_GPU_before_approval': True, 'original_confirmations_and_lockboxes_excluded': True}


def eligible_metadata(blocked):
    # Match only flat identifying metadata. The original confirmation prompts never enter a parser.
    head = re.compile(rb'"genus":"([a-z]+)","last_input_token_id":(\d+),"n_tokens":(\d+),"position":(\d+),')
    tail = re.compile(rb'"taxon":"([A-Za-z]+ [a-z]+)","taxonomy_family":"([A-Za-z]+)","taxonomy_order":"([A-Za-z]+)"')
    expected = read(PARENT / 'capacity-audit.private.json')['eligible_unique_genera']
    rows, n = [], 0
    with (PARENT / 'eligible-genus-pairs.private.json').open('rb') as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for match in head.finditer(data):
            genus = match.group(1).decode('ascii')
            n += 1
            if genus in blocked:
                continue
            details = tail.match(data, match.end())
            if details is None:
                raise ValueError('missing explicit taxonomy provenance')
            taxon, family, order = [m.decode('ascii') for m in details.groups()]
            rows.append({'genus': genus, 'taxon': taxon, 'taxonomy_family': family, 'taxonomy_order': order,
                         'n_tokens': int(match.group(3)), 'last_input_token_id': int(match.group(2)), 'position': int(match.group(4))})
    if n != expected or len({r['genus'] for r in rows}) != len(rows):
        raise ValueError('audited available genus index is incomplete')
    return rows


def verify_novel(archive):
    reserved = PARENT / 'proposed-genus-roster.private.json'
    with reserved.open('rb') as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
        protected = {m.group(1).decode('ascii') for m in re.finditer(rb'"genus":"([a-z]+)"', data)}
    if len(protected) != 136:
        raise ValueError('previous 40+96 genus exclusion metadata differs')
    occupied, ids = set(), set()
    for offset in range(0, 6000, 200):
        page = archive.request('/runs?' + urlencode({'snapshot': SNAPSHOT, 'domain': 'KN', 'limit': 200, 'offset': offset}))
        for item in page.get('items', page.get('runs', [])):
            ids.add(item['id'])
            occupied.update(tag.removeprefix('taxon-genus:') for tag in item['plan']['family_ids'] if tag.startswith('taxon-genus:'))
        if len(ids) >= page['total']:
            break
    if len(ids) != page['total']:
        raise ValueError('official archive genus coverage incomplete')
    return eligible_metadata(occupied | protected), {'query_count': len(ids), 'reserved_136_excluded': True,
            'metadata_only_on_prior_confirmation': True, 'excluded_prior_roster_sha256': file_sha(reserved)}


def freeze_roster(available):
    from transformers import AutoTokenizer

    tokenizer_dir = ROOT / 'models/hf/Qwen3-14B'
    if file_sha(tokenizer_dir / 'tokenizer.json') != TOKENIZER_SHA:
        raise ValueError('frozen tokenizer differs')
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True, trust_remote_code=False)
    by_length = defaultdict(list)
    for row in available:
        by_length[row['n_tokens']].append(row)
    selected, used = [], set()
    for chunk, targets in QUOTAS.items():
        families, orders = Counter(), Counter()
        for length, count in targets.items():
            candidates = sorted(by_length[length], key=lambda row: sha256(f'{SEED}:{chunk}:{row["genus"]}'.encode()).digest())
            made = 0
            for row in candidates:
                genus = row['genus']
                fam, order = row['taxonomy_family'], row['taxonomy_order']
                if genus in used or families[fam] >= 7 or orders[order] >= 36:
                    continue
                name = row['taxon']
                museum = candidate_item('goodfire', name)['text']
                field = (f'An adult specimen of {name} is described in a published field guide. '
                         'The observer is identifying a visible property of the upperparts of this bird. '
                         'The main visible hue of the adult upperpart plumage is')
                arms = {}
                for frame, text in [('museum', museum), ('field', field)]:
                    ids = tokenizer.apply_chat_template([{'role': 'user', 'content': text}], tokenize=True,
                                                        add_generation_prompt=True, enable_thinking=False, return_dict=False)
                    if len(ids) != length or ids[row['position']] != row['last_input_token_id']:
                        raise ValueError('approved frame tokenizer identity did not match stored metadata')
                    arms[frame] = {'text': text, 'input_ids': ids, 'input_ids_sha256': digest(ids),
                                   'item_id': 'paired-rank-' + sha256(f'{SEED}:{genus}:{frame}'.encode()).hexdigest()[:18]}
                if sum(x != y for x, y in zip(arms['museum']['input_ids'], arms['field']['input_ids'], strict=True)) != 7:
                    raise ValueError('the original contrast changed')
                selected.append(row | {'family_id': 'taxon-genus:'+genus, 'chunk': chunk, 'frames': arms})
                used.add(genus)
                families[fam] += 1
                orders[order] += 1
                made += 1
                if made == count:
                    break
            if made != count:
                raise ValueError('qualified material does not fill the draft quotas')
    wrong_genus = {}
    for length in QUOTAS['chunk_a']:
        paired = [row['genus'] for row in selected if row['n_tokens'] == length]
        paired.sort(key=lambda name: sha256(f'{SEED}:wrong:{name}'.encode()).digest())
        wrong_genus.update(dict(zip(paired, paired[1:]+paired[:1], strict=True)))
    return selected, wrong_genus


def main():
    center, archive = Center(CENTER, TOKEN_FILE), Client(CENTER, token_file=TOKEN_FILE)
    assert_sealed(center)
    actual = archive.request('/runs/' + RUN + '/receipt?verify=true')
    if actual['receipt_sha256'] != read(OUT / 'readback.json')['receipt_sha256'] or not actual['readback_verified']:
        raise ValueError('archive of the CPU discovery audit cannot be reused')
    allow, dedup = verify_novel(archive)
    counted = Counter(row['n_tokens'] for row in allow)
    roster, wrong = freeze_roster(allow)
    potential = OUT / 'prospective'
    actual_fields = read(OUT / 'case_results.json')
    a = np.array([row['layers']['B39']['museum']['P_BF16'] for row in actual_fields])
    b = np.array([row['layers']['B39']['field']['P_BF16'] for row in actual_fields])
    slope = max(0, float(np.cov(a, b, ddof=0)[0, 1]/np.var(a)))
    models = read(OUT / 'frozen-validation-models.json') | {'positive_product_affine': {'slope': slope,
        'intercept': float(b.mean()-slope*a.mean())}, 'pair_control_genus_permutation': wrong,
        'audit_receipt_sha256': actual['receipt_sha256']}
    save(potential / 'frozen-predictors.private.json', models)
    save(potential / 'roster.private.json', roster)
    source = archive.request('/runs/' + RUN)['plan']
    draft = source | {'title': 'C022 同句式对照的属级排序反转验证 · 96 新属拟审',
        'objective': '用新属区分同一输出尺度漂移、共同 G/U 非线性和由个体先前状态解释的次序变化',
        'principle': '同种同长配对和冻结四预测器，技术验收分批，收齐后按全体新属一次评分',
        'hypothesis': '若出现实质秩漂移，共用输出仿射不足；早层成对 G/U 对其变化有预测增量',
        'alternatives': '共同 G/U 非线性、微小 BF16 格点翻转、同长度而非同属的统计、早层响应依赖未见样本',
        'criteria': '遵照冻结判定和预算，不用于重开 C022 原确认或锁箱，不进行干预',
        'family_ids': [row['family_id'] for row in roster],
        'dataset': {'id': SEED, 'revision': 'proposed-v1', 'case_count': 192,
                    'exposure': 'fresh for this study in the checked archive and local open stimuli; prior draft and seals excluded',
                    'content_sha256': digest(roster), 'split_manifest_sha256': digest([(r['family_id'], r['chunk']) for r in roster])},
        'acquisition': source['acquisition'] | {'inputs_sha256': file_sha(potential / 'roster.private.json'),
                      'code_sha256': file_sha(Path(__file__)), 'capture': source['acquisition']['capture'] | {
                          'targets': ['B39/U5605'], 'readouts': ['last_actual_input']}},
        'analysis': {'method_version': SEED, 'code_sha256': file_sha(Path(__file__)), 'scoring_sha256': digest(GATES),
                     'selection': {'gates': GATES, 'model_sha256': file_sha(potential / 'frozen-predictors.private.json'),
                         'audit_receipt_sha256': actual['receipt_sha256'], 'requires_execution_binding_after_approval': True},
                     'required_artifact_roles': ['script', 'protocol', 'case_results', 'questions', 'reproducibility', 'results', 'log', 'native_field']}}
    validate_plan(draft)
    result = archive.preflight(draft)
    if any(set(row['reasons']) & {'same_analysis_key', 'same_acquisition_key', 'shared_language_family'} for row in result['matches']):
        raise ValueError('prospective sample preflight found an overlapping design')
    save(potential / 'preflight.private.json', result)
    save(potential / 'draft-plan.private.json', draft)
    save(potential / 'approval-draft.json', {'state': 'pending_researcher_approval', 'gates': GATES,
         'new_genera': len(roster), 'residual_capacity_by_length': dict(counted), 'preflight_id': result['preflight_id'],
         'dedup': dedup, 'roster_sha256': file_sha(potential / 'roster.private.json'),
         'frozen_predictors_sha256': file_sha(potential / 'frozen-predictors.private.json'),
         'no_GPU_started': True, 'old_confirmations_and_lockboxes_sealed': True, 'external_participation': False})
    print('Protected prospective preflight complete: 96 paired genera, no registration, no GPU.', flush=True)


if __name__ == '__main__':
    main()
