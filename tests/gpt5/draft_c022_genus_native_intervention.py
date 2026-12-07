"""Prepare and check a private C022 intervention proposal without loading model weights."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from c022_genus_frame_rank_audit import assert_sealed
from c022_genus_layer_contribution import OUT, RUN
from draft_c022_genus_rank_validation import SNAPSHOT, TOKENIZER_SHA, verify_novel
from prepare_fleet_lockbox_revision import candidate_item
from run_c022_discovery_online import read
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan
from verify_c022_center_online import CENTER, ROOT, TOKEN_FILE, Center


SEED = 'c022-native-local-write-and-choice-v1'
QUOTAS = {55: 4, 56: 18, 57: 20, 58: 14, 59: 8}
FRAMES = ('museum', 'field')
COLOURS = ('black', 'white', 'gray', 'grey', 'brown', 'red', 'orange', 'yellow', 'green', 'blue', 'purple', 'pink')
BUDGET = {'calibration_max_gpu_seconds': 720, 'confirmation_max_gpu_seconds': 2160, 'total_max_gpu_seconds': 2880}
CONDITIONS = [
    'exact native no-op across B28/B38/B39',
    'B28 local write transplant', 'B28 orthogonal equal-dose control',
    'B38 local write transplant', 'B38 orthogonal equal-dose control',
    'joint B28/B38 local writes', 'joint orthogonal equal-dose control',
    'B28 transplant with B38 state projection clamped to clean recipient',
    'B28 transplant with equal-dose orthogonal B38 state clamp',
    'B28 transplant with B38 projected native rescue',
    'joint transplant with native recipient B39 G',
    'joint transplant with native recipient B39 U',
    'joint transplant with native recipient B39 product',
    'joint transplant with native B39 product rescue',
    'clean recipient with native donor B39 product',
    'clean recipient with equally sized matched-unit B39 output change',
    'B28 transplant with native recipient B39 product',
    'B38 transplant with native recipient B39 product',
    'joint transplant with equally sized matched-unit B39 output change',
    'joint equal-dose wrong-genus donor with matching input length',
]
GATES = {
    'technical': {'calibration_genera': 12, 'confirmation_genera': 64, 'calibration_technical_only': True,
                  'originals_match_BF16_target_on_calibration_questions': 24, 'no_op_logits_and_target_bit_exact': True,
                  'minimum_matched_genera_calibration': 10, 'minimum_matched_genera_confirmation': 54,
                  'dose_relative_error_max': .05, 'amplitude_RMS_relative_error_max': .01,
                  'max_projected_control_leak_fraction': .05},
    'activation': {'minimum_eligible_genera': 32, 'mean_normalized_donor_motion_gain_min': .15,
                   'P_normalization_floor': .03125, 'layer_preference_normalized_gap_min': .10,
                   'lower_simultaneous_bound_strictly_positive': True},
    'path': {'minimum_fraction_lost_and_restored': .5, 'maximum_rescue_residual_error_fraction': .1,
             'path_gate_lower_bound_strictly_positive': True},
    'logits': {'minimum_behavior_genera': 32, 'minimum_mean_donor_margin_gain_in_logit_units': .15,
               'lower_simultaneous_bound_strictly_positive': True, 'freeze_contrasts_on_clean_baselines_only': True},
    'word_choice': {'minimum_distinct_native_palette_winner_genera': 16, 'minimum_net_switch_advantage': .10,
                    'lower_simultaneous_bound_strictly_positive': True,
                    'scope': 'unforced whole-vocabulary first token; one-token colour vocabulary only'},
    'sampling': {'resamples': 30000, 'seed': 3602, 'unit': 'genus', 'strata': 'token length',
                 'multiplicity': 'paired one-sided Bonferroni lower bounds within each frozen endpoint family; 0.05 family error'},
}


def calibration_panel():
    misses = read(OUT / 'missed_pairs.json')
    cases = {row['genus_id']: row for row in read(OUT / 'case_results.json')}
    cases_input = {row['item_id']: row for row in read(OUT / 'questions.json')}
    categories = (
        ('narrow_U', 2, lambda row: row['C_miss_reason']=='right_sign_too_small' and row['variant_robust_hits']['oracle_U']),
        ('wrong_U', 2, lambda row: row['C_miss_reason']=='wrong_sign' and row['variant_robust_hits']['oracle_U']),
        ('G_only', 1, lambda row: row['variant_robust_hits']['oracle_G'] and not row['variant_robust_hits']['oracle_U']),
        ('BF16_sensitive', 1, lambda row: not row['variant_robust_hits']['oracle_GU']),
    )
    chosen, used = [], set()
    for label, n, eligible in categories:
        start = len(chosen)
        for row in sorted(misses, key=lambda item: (-abs(item['native_field_gap']), item['genera'])):
            ids = row['genera']
            if eligible(row) and not used.intersection(ids):
                for genus in ids:
                    frames = {frame: cases_input[cases[genus]['frames'][frame]['case_id']] for frame in FRAMES}
                    chosen.append({'family_id': genus, 'frames': frames, 'category': label, 'paired_counterexample': ids})
                used.update(ids)
                if len(chosen)-start == 2*n:
                    break
        if len(chosen)-start != 2*n:
            raise ValueError('too few disjoint prior counterexamples for technical calibration')
    return chosen


def confirmation_panel(available, excluded):
    from transformers import AutoTokenizer

    tokenizer_dir = ROOT / 'models/hf/Qwen3-14B'
    if file_sha(tokenizer_dir / 'tokenizer.json') != TOKENIZER_SHA:
        raise ValueError('frozen tokenizer differs')
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True, trust_remote_code=False)
    chosen, families, orders = [], Counter(), Counter()
    for length, n in QUOTAS.items():
        candidates = [row for row in available if row['n_tokens'] == length and 'taxon-genus:'+row['genus'] not in excluded]
        candidates.sort(key=lambda row: sha256(f'{SEED}:{row["genus"]}'.encode()).digest())
        start = len(chosen)
        for row in candidates:
            family, order = row['taxonomy_family'], row['taxonomy_order']
            if families[family] >= 6 or orders[order] >= 34:
                continue
            name = row['taxon']
            texts = (candidate_item('goodfire', name)['text'],
                     f'An adult specimen of {name} is described in a published field guide. '
                     'The observer is identifying a visible property of the upperparts of this bird. '
                     'The main visible hue of the adult upperpart plumage is')
            frames = {}
            for frame, text in zip(FRAMES, texts, strict=True):
                ids = tokenizer.apply_chat_template([{'role': 'user', 'content': text}], tokenize=True,
                                     add_generation_prompt=True, enable_thinking=False, return_dict=False)
                if len(ids) != length or ids[-1] != row['last_input_token_id'] or len(ids)-1 != row['position']:
                    raise ValueError('same-length input or native readout changed')
                frames[frame] = {'text': text, 'input_ids': ids, 'input_ids_sha256': digest(ids), 'item_id':
                                 'paired-native-'+sha256(f'{SEED}:{name}:{frame}'.encode()).hexdigest()[:18]}
            if sum(x != y for x, y in zip(*(frames[frame]['input_ids'] for frame in FRAMES), strict=True)) != 7:
                raise ValueError('frame contrast differs from the original contrast')
            chosen.append(row | {'family_id': 'taxon-genus:'+row['genus'], 'frames': frames})
            families[family] += 1
            orders[order] += 1
            if len(chosen)-start == n:
                break
        if len(chosen)-start != n:
            raise ValueError(f'token length {length}: selected {len(chosen)-start}/{n} from {len(candidates)} candidate genera')
    groups = defaultdict(list)
    for row in chosen:
        groups[row['n_tokens']].append(row['family_id'])
    wrong_genus = {i: j for ids in groups.values() for i, j in zip(ids, ids[1:]+ids[:1], strict=True)}
    palette = defaultdict(set)
    for colour in COLOURS:
        for spelling in (colour, colour.title(), ' '+colour, ' '+colour.title()):
            ids = tokenizer.encode(spelling, add_special_tokens=False)
            if len(ids) == 1 and tokenizer.decode(ids).strip().casefold() == colour:
                palette['gray' if colour == 'grey' else colour].add(ids[0])
    palette = {key: sorted(ids) for key, ids in palette.items()}
    if len(palette) != len(COLOURS)-1 or len(set(i for ids in palette.values() for i in ids)) != sum(map(len, palette.values())):
        raise ValueError('single-token colour palette is incomplete or overlaps')
    return chosen, wrong_genus, palette


def main():
    proposal = OUT / 'native-proposal'
    checked_dir(proposal, 16*2**20, operation='C022 私有原生干预审批材料')
    center, archive = Center(CENTER, TOKEN_FILE), Client(CENTER, token_file=TOKEN_FILE)
    assert_sealed(center)
    receipt = archive.request('/runs/' + RUN + '/receipt?verify=true')
    if (receipt['receipt_sha256'] != read(OUT / 'readback.json')['receipt_sha256']
            or not receipt['readback_verified'] or receipt['archive_state'] != 'server_verified'):
        raise ValueError('missing verified layer audit')
    audited = {row['name']: row['sha256'] for row in receipt['artifacts']}
    if any(file_sha(OUT / name) != audited[name] for name in ('missed_pairs.json', 'questions.json', 'case_results.json')):
        raise ValueError('local calibration selection inputs do not match archive')
    available, history = verify_novel(archive)
    calibration = calibration_panel()
    excluded = {row['genus_id'] for row in read(OUT / 'case_results.json')}
    confirmation, wrong_genus, palette = confirmation_panel(available, excluded)
    if len({row['family_id'] for row in confirmation}) != 64 or len(calibration) != 12:
        raise ValueError('invalid proposal sample count')
    save(proposal / 'calibration.private.json', calibration)
    save(proposal / 'confirmation.private.json', confirmation)
    save(proposal / 'palette.private.json', palette)
    save(proposal / 'wrong-genus.private.json', wrong_genus)
    plan_spec = proposal / '干预方案-待审批.md'
    approval = {'state': 'pending_researcher_approval', 'source_receipt_sha256': receipt['receipt_sha256'],
                'technical_calibration_genera': len(calibration), 'new_confirmation_genera': len(confirmation),
                'confirmation_lengths': dict(QUOTAS), 'remaining_metadata_pool': len(available), 'dedup_history': history,
                'calibration_sha256': file_sha(proposal / 'calibration.private.json'),
                'confirmation_sha256': file_sha(proposal / 'confirmation.private.json'),
                'palette_sha256': file_sha(proposal / 'palette.private.json'),
                'wrong_genus_sha256': file_sha(proposal / 'wrong-genus.private.json'),
                'protocol_spec_sha256': file_sha(plan_spec), 'gates': GATES, 'budget': BUDGET,
                'operating_rule': 'Freeze and audit the CUDA runner against this specification before starting. No authorization via preflight.',
                'model_snapshot': SNAPSHOT, 'tokenizer_sha256': TOKENIZER_SHA, 'conditions': CONDITIONS,
                'old_confirmations_and_v3_sealed': True, 'external_participation': False, 'no_GPU_started': True}
    parent = archive.request('/runs/' + RUN)['plan']
    plan = parent | {'title': 'C022 B28/B38 原生写入、B39 G/U 及首词选择 · 私有待审',
        'objective': '分辨 B28 是否提供被 B38 传递的计算、B38 是否独立写入，以及 B39/U5605 是否改变最终首词',
        'principle': '同物种成对本地写入移植、等幅等位对照、B38 投影钳制及原生恢复、末层分项回置和自由首 token',
        'hypothesis': 'B38 分项预测领先对应因果写入，B28 贡献可能经 B38 传递，末层 G 与 U 对输出的作用可分开测试',
        'alternatives': 'B38 只是靠近测量端点；旁路影响输出；共同层剂量、同层非目标写出、BF16 误差或边际变化未到换词',
        'criteria': '技术校准先通过；冻结剂量、行为门、独立属及统计门；无结果前不得改样本、阈值或选词口径',
        'family_ids': [row['family_id'] for row in confirmation],
        'dataset': {'id': SEED, 'revision': 'private-pending-v1', 'exposure': 'private 64 new paired genera only',
                    'content_sha256': digest(confirmation), 'split_manifest_sha256': digest([row['family_id'] for row in confirmation]),
                    'case_count': 128},
        'acquisition': parent['acquisition'] | {'inputs_sha256': approval['confirmation_sha256'],
            'code_sha256': file_sha(Path(__file__)), 'capture': {'layers': [28,38,39],
                'readouts': ['last_actual_input', 'first_unforced_token'], 'targets': ['B39/U5605'],
                'boundary': 'B28/B38 native attention and MLP writes; B39 G/U, product, residual and final lm_head'},
            'generation': {'generated_tokens': 1, 'do_sample': False, 'thinking': False, 'left_pad': 80, 'batch_max': 8}},
        'analysis': parent['analysis'] | {'method_version': SEED+'-proposal', 'code_sha256': file_sha(Path(__file__)),
            'scoring_sha256': digest(GATES), 'selection': approval}}
    validate_plan(plan)
    check = archive.preflight(plan)
    if any(set(row['reasons']) & {'same_analysis_key', 'same_acquisition_key', 'shared_language_family'} for row in check['matches']):
        raise ValueError('prospective material already overlaps a registered run')
    assert_sealed(center)
    save(proposal / 'draft-plan.private.json', plan)
    save(proposal / 'preflight.private.json', check)
    save(proposal / 'approval-draft.json', approval | {'preflight_id': check['preflight_id'], 'plan_sha256': digest(plan)})
    print('private proposal pending researcher approval', check['preflight_id'], len(available), flush=True)


if __name__ == '__main__':
    main()
