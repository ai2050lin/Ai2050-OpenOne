"""Verify the paired roster and obtain private preflight receipts without registering a run."""

import math
from pathlib import Path
import statistics

from draft_c022_b28_genus_frame_transfer import (
    CALIBRATION_N, HOLDOUT_N, OUT, ROOT, SNAPSHOT, TOKENIZER_SHA, exclusions, progress,
)
from c022_b28_b38_preflight import check_sealed
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan
from verify_c022_center_online import CENTER, TOKEN_FILE, Center, check_center


STAGES = {'calibration': CALIBRATION_N, 'independent': HOLDOUT_N}
GATES = {
    'target': 'B39/U5605 native BF16 middle activation, only at last actual input token',
    'features': ['effective token length', 'genus letters', 'species epithet letters', 'B28 residual RMS',
                 'one B28 or B38 BF16 projection product using B39 G/U weights and RMSNorm'],
    'fit': {'method': 'ridge', 'alpha': 1, 'train_only_standardization': True, 'unpenalized_intercept': True,
            'directions': ['museum_to_field', 'field_to_museum'], 'same_frame_controls': True},
    'technical': {'complete_paired_genera_each_stage': STAGES, 'input_identity_length_token_position_exact': True,
                  'native_gu': 'reuse existing same-shape and FP64 dot tolerance; BF16 product bit-exact',
                  'distinct_native_targets_min_per_frame': 8},
    'matched_comparison': {'pair_count_per_layer_per_source_frame': 20,
                           'g_u_weight_norm_and_projection_rms_ratio': [0.8, 1.25],
                           'weight_cosine_absolute_difference_max': 0.10,
                           'g_turn': -1.2784645428, 'g_branch_and_u_sign_occupancy_difference_max': 0.10,
                           'selection': 'calibration source frame only; SHA256 ordering with stage seed',
                           'calibration_comparator': 'text and common B28 RMS without product',
                           'independent_comparator': 'strongest calibration cross-frame LOFO among fixed matched IDs and text/RMS only; ties by ID'},
    'calibration': {'cross_frame_rho_min_each_direction': 0.20, 'delta_rho_vs_text_rms_min_each_direction': 0.05,
                    'at_least_one_layer_passes_both': True, 'loo_split_unit': 'genus; both rows out'},
    'independent': {'cross_frame_rho_min_each_direction': 0.30, 'delta_rho_min_each_direction': 0.10,
                    'same_frame_rho_min_each_direction': 0.30,
                    'same_frame_delta_vs_text_rms_min_each_direction': 0.05,
                    'lower_confidence_bound_delta_strictly_positive': True, 'bootstrap_iterations': 30000,
                    'one_sided_confidence_per_primary_comparison': 0.9875, 'multiplicity': 4,
                    'bootstrap_unit': 'held-out genus, both frames and all models together, stratify by token length',
                    'bootstrap_seed': 20261129},
    'budget_seconds': {'calibration': 480, 'independent_if_calibration_passes': 960, 'total': 1440},
    'no_gpu_before_approval': True, 'external_participation': False,
}


def verify_roster(rows, center_data):
    from transformers import AutoTokenizer

    excluded, _, _ = exclusions(center_data)
    tokenizer_path = ROOT / 'models/hf/Qwen3-14B'
    if file_sha(tokenizer_path / 'tokenizer.json') != TOKENIZER_SHA:
        raise ValueError('tokenizer file differs')
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True, trust_remote_code=False)
    eligible = {row['genus'] for row in read(OUT / 'eligible-genus-pairs.private.json')}
    if ({row['genus'] for row in rows} & excluded or len({row['genus'] for row in rows}) != len(rows)
            or any(row['genus'] not in eligible for row in rows)):
        raise ValueError('roster identity overlaps or diverges from audited capacity')
    summary = read(OUT / 'roster-summary.json')
    for stage, n in STAGES.items():
        sub = [row for row in rows if row['split'] == stage]
        if len(sub) != n or any(sum(r['n_tokens'] == int(k) for r in sub) != v
                                for k, v in summary['paired_token_length_quotas'][stage].items()):
            raise ValueError('stage quota differs')
    changed = []
    for row in rows:
        for frame in ('museum', 'field'):
            prompt = row['frames'][frame]
            ids = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt['text']}], tokenize=True,
                                                add_generation_prompt=True, enable_thinking=False, return_dict=False)
            if (ids != prompt['input_ids'] or digest(ids) != prompt['input_ids_sha256'] or len(ids) != row['n_tokens']
                    or row['position'] != len(ids)-1 or ids[row['position']] != row['last_input_token_id']
                    or prompt['text'].count(row['taxon']) != 1):
                raise ValueError('identity, tokenization or readout mismatch')
        a, b = [row['frames'][name]['input_ids'] for name in ('museum', 'field')]
        changed.append(sum(x != y for x, y in zip(a, b, strict=True)))
    return {'genus_disjoint': True, 'rows_retokenized_individually': len(rows)*2,
            'only_expected_prompt_variation': set(changed) == {7}, 'differing_token_positions_per_pair': sorted(set(changed)),
            'zero_gpu_forwards': True}


def power_scenarios():
    """Transparent planning approximation on paired Fisher-z correlation estimates."""
    normal = statistics.NormalDist()
    alpha = 1 - GATES['independent']['one_sided_confidence_per_primary_comparison']
    z_critical = normal.inv_cdf(1-alpha)
    calculations = []
    for candidate, comparison in ((.40, .20), (.50, .20), (.55, .20), (.60, .20)):
        for estimate_correlation in (0.0, .50):
            se = math.sqrt(2*(1-estimate_correlation)/(HOLDOUT_N-3))
            z_gap = math.atanh(candidate) - math.atanh(comparison)
            power = normal.cdf(z_gap/se-z_critical)
            calculations.append({'hypothetical_rho_layer': candidate, 'hypothetical_rho_control': comparison,
                                 'hypothetical_correlation_of_estimates': estimate_correlation,
                                 'single_direction_detection_probability': power,
                                 'two_direction_probability_if_independent': power**2})
    return {'n_genera': HOLDOUT_N, 'one_sided_alpha_per_primary_test': alpha, 'scenarios': calculations,
            'limits': 'Approximate planning sensitivity for the significance gate alone. Spearman, BF16 ties, effect-size and both-direction gates can differ.'}


def proposed_plan(stage, rows, center_data):
    selected = [row for row in rows if row['split'] == stage]
    refs = ['c022_b20_successor_capture.py', 'c022_b20_successor_score.py', 'c022_b28_independent_score.py',
            'draft_c022_b28_genus_frame_transfer.py', Path(__file__).name]
    manifest = {name: file_sha(Path(__file__).with_name(name)) for name in refs}
    acquired = center_data['source_plan']['acquisition'] | {
        'inputs_sha256': digest([(row['family_id'], [(name, val['input_ids_sha256']) for name, val in row['frames'].items()])
                                 for row in selected]),
        'code_sha256': digest(manifest),
    }
    plan = {'schema': 'research_test_plan.v1', 'kind': 'real', 'title': f'C022 同种同长的 B28/B38 整属跨句式迁移（拟审 {stage}）',
            'objective': '判断一套训练于单一原句式的 B28/B38 早层读出能否预测未见属和另一原句式的后续原生活动',
            'principle': '同物种、同长度、同尾词元，两句按整属分组。只用训练句式拟合，同属两句共同留出。',
            'hypothesis': '至少一层在两个方向上稳定超出共用文本/RMS和匹配对照',
            'alternatives': '共用词面、句式边际、抽样波动、操控前回归不稳或少量匹配控制',
            'criteria': f'{stage}：参见冻结 GATES。允许强信号的双向检验，保留小效应、无匹配和反例。',
            'domains': ['KN'], 'family_ids': [row['family_id'] for row in selected],
            'dataset': {'id': 'c022-b28-b38-genus-frame-transfer-v1', 'revision': stage+'-v1-review',
                        'content_sha256': digest(selected), 'split_manifest_sha256': digest([(r['genus'], r['split']) for r in rows]),
                        'case_count': 2*len(selected), 'exposure': 'new pairing proposal, known archive and sealed-family exclusion'},
            'acquisition': acquired,
            'analysis': {'method_version': 'c022-genus-frame-transfer-v1-review', 'code_sha256': file_sha(Path(__file__)),
                         'scoring_sha256': digest(GATES), 'selection': {'stage': stage, 'gates': GATES, 'code_basis': manifest,
                             'source_reuse_receipt': center_data['source_receipt_sha256'],
                             'review_only': True, 'executable_runner_binding_required_after_approval': True},
                         'required_artifact_roles': ['script', 'questions', 'protocol', 'case_results', 'results', 'log',
                                                     'reproducibility', 'native_field']}}
    validate_plan(plan)
    return plan


def main():
    roster_path = OUT / 'proposed-genus-roster.private.json'
    center_data = read(OUT / 'center-dedup.private.json')
    rows = read(roster_path)
    verified = verify_roster(rows, center_data)
    if not verified['only_expected_prompt_variation']:
        raise ValueError('an original sentence pair has no actual token variation')
    save(OUT / 'roster-verification.json', verified)
    save(OUT / 'power-planning.json', power_scenarios())
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, '1.0.53')
    check_sealed(center)
    center.request('/api/test-archive/runs/c022-goodfire-b28-real-gu-120-v1-independent', expected=404)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    preflights = {}
    for stage in STAGES:
        protocol = proposed_plan(stage, rows, center_data)
        save(OUT / f'{stage}-proposal.private.json', protocol)
        result = archive.preflight(protocol)
        if (result['plan_sha256'] != digest(protocol)
                or any('same_analysis_key' in r['reasons'] or 'same_acquisition_key' in r['reasons']
                       for r in result['matches'])):
            raise ValueError('preflight found an exact analysis/acquisition or the plan digest differed')
        save(OUT / f'{stage}-preflight.private.json', result)
        preflights[stage] = {'id': result['preflight_id'], 'plan_sha256': result['plan_sha256']}
    save(OUT / 'approval-draft.json', {'state': 'pending_researcher_approval', 'snapshot': SNAPSHOT,
            'tokenizer_sha256': TOKENIZER_SHA, 'roster_sha256': file_sha(roster_path), 'gates': GATES,
            'preflights': preflights, 'model_forwards': 0, 'no_gpu_run_registered': True,
            'older_confirmations_and_v3_lockboxes_sealed': True, 'external_participation': False})
    progress('已用单题方式复核 272/272 条分词。两阶段取得正式预检回执，待审批。')


if __name__ == '__main__':
    main()
