"""Evaluate the frozen technical, layer, path and choice gates on C022 BF16 archives."""

from collections import Counter

import numpy as np

from c022_b20_successor_score import signed_ulp
from c022_genus_frame_rank_audit import gap_floor
from c022_lockbox_native import TARGET_UNIT
from deploy.test_archive_client import save
from run_c022_discovery_online import read
from shared.dist_protocol.mechanism_trace import unbits


def technical(directory, expected, old=None):
    questions = read(directory / 'questions.json')
    batches = read(directory / 'captured-cases.json')
    complete = read(directory / 'capture-complete.json')
    cases = []
    previous_checks = []
    if len(questions) != 2*expected or len(batches)*4 != expected or complete['paired_genera'] != expected:
        raise ValueError('native batches or roster are incomplete')
    for n, batch in enumerate(batches):
        found = questions[n*8:n*8+8]
        if batch['genera'] != [row['family_id'] for row in found[1::2]]:
            raise ValueError('native batch identity differs from the acquired roster')
        gate = {key: batch[key] for key in ('noop_logits_exact', 'noop_product_exact', 'B38_rescue_exact', 'B39_rescue_exact')}
        for i, row in enumerate(batch['genera']):
            cases.append({'genus': row, 'matched': batch['matched'][i], 'bitwise_checks': {key: values[i] for key, values in gate.items()},
                          'unmatched_reasons': [key for key, values in batch['dose_checks'].items() if not values[i]]})
        with np.load(directory / f'native-clean-{n:02d}.npz', allow_pickle=False) as clean:
            native_product = clean['b39_mid'][:, TARGET_UNIT]
            raw_gu = np.column_stack([clean[key] for key in ('b39_g', 'b39_u')])
            if old is not None:
                for i, row in enumerate(found):
                    original = old[row['item_id']]
                    archived_gu = np.asarray(original['b39_gu'], dtype=np.float32)
                    archived_bits = (archived_gu.view(np.uint32) >> 16).astype(np.uint16)
                    difference = unbits(raw_gu[i]).astype(float)-archived_gu
                    ok = (abs(difference) <= signed_ulp(archived_bits, difference)-1e-4).all()
                    previous_checks.append({'case_id': row['item_id'], 'product_exact': bool(native_product[i] == original['b39_y_bf16_word']),
                                            'G_U_within_one_BF16_spacing': bool(ok)})
    failures = []
    n_paired = sum(case['matched'] for case in cases)
    if n_paired < (10 if old is not None else 54):
        failures.append(f'only {n_paired}/{expected} genera met all frozen matching requirements')
    if old is not None and any(not (r['product_exact'] and r['G_U_within_one_BF16_spacing']) for r in previous_checks):
        failures.append('clean original product or G/U did not match the archived tolerance')
    bit_fail = [case['genus'] for case in cases if not all(case['bitwise_checks'].values())]
    if bit_fail:
        failures.append('native no-op or same-context rescue was not bitwise exact')
    timing = complete['startup_seconds']+(complete['seconds']-complete['startup_seconds'])*64/expected
    if old is not None and timing > 2160:
        failures.append('measured calibration throughput is over the 36-minute confirmation budget')
    return {'technical_gate_passed': not failures, 'scientific_scores_computed': False, 'n_genera': expected,
            'matched_genera': n_paired, 'bitwise_failed_genera': bit_fail, 'failures': failures,
            'estimated_confirmation_gpu_seconds': timing if old is not None else None,
            'native_prior_identity': previous_checks, 'by_genus': cases,
            'dose_fail_counts': dict(Counter(reason for r in cases for reason in r['unmatched_reasons']))}


def bootstrap(values, lengths, eligible, multiplicity):
    chosen = values[eligible]
    if not len(chosen):
        return {'n': 0, 'mean': None, 'simultaneous_lower': None, 'simultaneous_upper': None}
    stats = np.zeros(30000)
    rng = np.random.default_rng(3602)
    for length in sorted(set(lengths[eligible])):
        group = values[eligible & (lengths == length)]
        weights = rng.multinomial(len(group), np.full(len(group), 1/len(group)), len(stats))
        stats += weights @ group
    quantile = .05/multiplicity
    low, high = np.quantile(stats/len(chosen), [quantile, 1-quantile])
    return {'n': len(chosen), 'mean': float(chosen.mean()), 'simultaneous_lower': float(low), 'simultaneous_upper': float(high)}


def condition_summary(values, lengths, selected, n, minimum, multiplicity):
    result = bootstrap(values, lengths, selected, multiplicity)
    result['minimum_effect'] = minimum
    result['passed'] = (result['n'] >= n and result['mean'] >= minimum and result['simultaneous_lower'] > 0)
    if not result['passed']:
        result['failure'] = ('insufficient eligible genera' if result['n'] < n else
                             'point effect below threshold' if result['mean'] < minimum else 'simultaneous lower bound not positive')
    return result


def score(directory, report, palette):
    names = sorted(palette)
    token_colour = {i: color for color, tokens in palette.items() for i in tokens}
    questions = read(directory / 'questions.json')
    rows = []
    for n in range(len(questions)//8):
        group = questions[n*8:n*8+8]
        with np.load(directory / f'native-clean-{n:02d}.npz', allow_pickle=False) as clean, np.load(
                   directory / f'native-edited-{n:02d}.npz', allow_pickle=False) as modified:
            original_logits = unbits(clean['logits']).astype(np.float64)
            edited_logits = unbits(modified['branch_logits']).astype(np.float64)
            if not np.isfinite(original_logits).all() or not np.isfinite(edited_logits).all():
                raise ValueError('a native logit is not finite')
            products = unbits(clean['b39_mid'][:, TARGET_UNIT]).astype(np.float64)
            values = unbits(modified['branch_gu_p']).astype(np.float64)
            for j in range(4):
                donor, recipient = group[2*j:2*j+2]
                logits = np.vstack((original_logits[2*j:2*j+2], edited_logits[:, j]))
                maximum = logits.max(axis=1)
                winners = logits.argmax(axis=1)
                ties = (logits == maximum[:, None]).sum(axis=1)
                colours = [token_colour.get(int(i)) if tied == 1 else None for i, tied in zip(winners, ties, strict=True)]
                colour_logits = np.column_stack([logits[:, palette[color]].max(axis=1) for color in names])
                field_ranking = np.argsort(-colour_logits[1], kind='stable')
                f, m = int(field_ranking[0]), int(np.argmax(colour_logits[0]))
                clean_palette_tie = bool((colour_logits[0] == colour_logits[0, m]).sum() > 1 or
                                         (colour_logits[1] == colour_logits[1, f]).sum() > 1)
                compare = m if m != f else int(field_ranking[1])
                margin = colour_logits[:, compare]-colour_logits[:, f]
                margin_floor = np.sum(gap_floor(colour_logits[:2, [compare, f]]))
                robust_margin = not clean_palette_tie and abs(margin[0]-margin[1]) > margin_floor
                word_eligible = (colours[0] is not None and colours[1] is not None and colours[0] != colours[1])
                rows.append({'genus': donor['family_id'], 'items': [donor['item_id'], recipient['item_id']], 'length': donor['n_tokens'],
                    'native_P': products[2*j:2*j+2].tolist(), 'arm_G_U_P': values[:, j].tolist(), 'native_top1_and_arms': winners.tolist(),
                    'winner_logit': maximum.tolist(), 'winner_ties': ties.tolist(), 'colours': colours, 'palette_pair': [names[f], names[compare]],
                    'margin_native_and_arms': margin.tolist(), 'margin_BF16_floor': float(margin_floor),
                    'margin_eligible': bool(robust_margin), 'word_eligible': bool(word_eligible), 'matched': report['by_genus'][4*n+j]['matched'],
                    'unmatched_reasons': report['by_genus'][4*n+j]['unmatched_reasons']})
    save(directory / 'case_results.json', rows)
    lengths = np.array([r['length'] for r in rows])
    eligible = np.array([r['matched'] for r in rows], dtype=bool)
    p = np.array([r['native_P'] for r in rows])
    base = p[:, 1]
    clean_gap = p[:, 0]-base
    target_gates = eligible & (abs(clean_gap) > gap_floor(p[:, 0])+gap_floor(base))
    arms = np.array([r['arm_G_U_P'] for r in rows])[:, :, 2]
    activity = (arms-base[:, None])*np.sign(clean_gap[:, None])/np.maximum(abs(clean_gap[:, None]), .03125)
    margins = np.array([r['margin_native_and_arms'] for r in rows])
    margin_gates = eligible & np.array([r['margin_eligible'] for r in rows])
    margin_move = (margins[:, 2:]-margins[:, 1:2])*np.sign(margins[:, 0:1]-margins[:, 1:2])
    words = np.array([[(color is not None and color == r['colours'][0]) for color in r['colours'][2:]] for r in rows], dtype=float)
    word_gates = eligible & np.array([r['word_eligible'] for r in rows])
    selected = {'B28': (2, 3), 'B38': (4, 5), 'joint': (6, 7), 'B39': (15, 16)}
    paired = lambda x, t, c: x[:, t-1]-x[:, c-1]
    active = {name: paired(activity, *armspec) for name, armspec in selected.items()}
    contrasts = {'B28': active['B28'], 'B38': active['B38'],
                 'B38_minus_B28': active['B38']-active['B28'], 'B28_minus_B38': active['B28']-active['B38'],
                 'joint_minus_B28': active['joint']-active['B28'], 'joint_minus_B38': active['joint']-active['B38']}
    layer_preference = {'B38_minus_B28', 'B28_minus_B38'}
    effects = {key: condition_summary(value, lengths, target_gates, 32, .10 if key in layer_preference else .15, 6)
               for key, value in contrasts.items()}
    effects['B39'] = {'status': 'target product is directly set in this arm, not an independent activation check'}
    margin_results = {key: condition_summary(paired(margin_move, *spec), lengths, margin_gates, 32, .15, 4) for key, spec in selected.items()}
    word_results = {key: condition_summary(paired(words, *spec), lengths, word_gates, 16, .10, 4) for key, spec in selected.items()}

    def path_gate(lost, restored, reference, rescue_error, use, parent_passed):
        loss = bootstrap(lost, lengths, use, 6)
        ref = float(reference[use].mean()) if use.any() else None
        recovered = bootstrap(restored, lengths, use, 6) if restored is not None else None
        remaining = float(abs(rescue_error[use]).mean()) if rescue_error is not None and use.any() else None
        loss_ok = (parent_passed and loss['n'] >= 32 and ref is not None and ref > 0 and
                   loss['mean'] >= .5*ref and loss['simultaneous_lower'] > 0)
        rescue_ok = (recovered is None or loss_ok and recovered['mean'] >= .5*loss['mean'] and
                     recovered['simultaneous_lower'] > 0 and remaining <= .1*ref)
        return {'loss': loss, 'recovery': recovered, 'upstream_mean': ref, 'rescue_mean_absolute_error': remaining,
                'upstream_passed': parent_passed, 'loss_passed': loss_ok, 'rescue_passed': rescue_ok if recovered is not None else None,
                'passed': loss_ok and rescue_ok, 'failure': None if loss_ok and rescue_ok else 'upstream, attenuation, recovery or sample gate failed'}

    paths = {'B28_through_B38': path_gate(paired(activity, 9, 8), paired(activity, 10, 8), active['B28'],
                                        paired(activity, 10, 2), target_gates, effects['B28']['passed'])}
    for name, return_arm in (('B28', 17), ('B38', 18), ('joint', 13)):
        edit, control = selected[name]
        restore = paired(margin_move, 14, 13) if name == 'joint' else None
        err = paired(margin_move, 14, 6) if name == 'joint' else None
        # Arm 19 provides a same-dose off-target B39 control for the joint clamp.
        comparison = 19 if name == 'joint' else edit
        paths[name+'_through_B39'] = path_gate(paired(margin_move, comparison, return_arm), restore,
                           paired(margin_move, edit, control), err, margin_gates, margin_results[name]['passed'])
    channels = {kind: bootstrap(paired(margin_move, 19, arm), lengths, margin_gates, 2) for kind, arm in (('G', 11), ('U', 12))}
    result = {'technical': report, 'n_genera': len(rows), 'effect_eligible': int(target_gates.sum()),
              'margin_eligible': int(margin_gates.sum()), 'word_eligible': int(word_gates.sum()),
              'B39_product_effects': effects, 'logit_margin_effects': margin_results, 'word_effects': word_results,
              'path_checks': paths, 'G_U_return_logit_diagnostics': channels,
              'B39_output_mediation_supported': {name: paths[name+'_through_B39']['passed'] and margin_results['B39']['passed']
                                                 for name in ('B28', 'B38', 'joint')},
              'joint_activation_effect': bootstrap(active['joint'], lengths, target_gates, 6),
              'joint_activation_interaction': bootstrap(active['joint']-active['B28']-active['B38'], lengths, target_gates, 6),
              'joint_wrong_genus_activation': bootstrap(paired(activity, 6, 20), lengths, target_gates, 6),
              'scope': 'last actual input; same pair museum to field; unforced first token; no real-colour claim'}
    save(directory / 'counterexamples.json', [r for n, r in enumerate(rows) if not eligible[n] or
         (target_gates[n] and (active['B28'][n] <= 0 or active['B38'][n] <= 0)) or
         (word_gates[n] and (words[n, 1] == 0 or words[n, 3] == 0 or words[n, 5] == 0 or words[n, 14] == 0))])
    return result
