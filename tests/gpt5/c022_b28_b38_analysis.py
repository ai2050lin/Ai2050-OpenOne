"""Decompose archived upstream G/U projections on the same 32 observed genera."""

from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from c022_b28_b38_preflight import METHOD, OUTPUT, RAW, RUN
from c022_b20_successor_score import load_captures
from c022_lockbox_native import TARGET_UNIT, ridge
from deploy.fleet_checker import spearman
from deploy.test_archive_client import save
from run_c022_discovery_online import read
from shared.dist_protocol.mechanism_trace import unbits
from shared.dist_protocol.test_archive import digest, file_sha


LAYERS = (20, 28, 36, 38, 39)


def rho(a, b):
    return spearman(a, b)


def describe(values):
    return {'mean': float(values.mean()), 'std': float(values.std()), 'median': float(np.median(values)),
            'min': float(values.min()), 'max': float(values.max()), 'positive': int(np.count_nonzero(values > 0)),
            'negative': int(np.count_nonzero(values < 0)), 'zero': int(np.count_nonzero(values == 0))}


def lofo(x, y):
    n = len(y)
    result = np.empty(n)
    for i in range(n):
        train = np.arange(n) != i
        w, bias = ridge(x[train], y[train])
        result[i] = x[i] @ w + bias
    return result


def score_predictions(p, y, frames):
    record = {'rho': rho(p, y), 'mae': float(np.mean(np.abs(p-y)))}
    record['frames'] = {f: rho(p[frames == f], y[frames == f]) for f in ('museum', 'field')}
    return record


def delta_identity(old_g, old_u, new_g, new_u, truth):
    gs = (new_g-old_g) * (old_u+new_u) / 2
    us = (new_u-old_u) * (old_g+new_g) / 2
    delta = new_g*new_u-old_g*old_u
    assert np.allclose(gs+us, delta, rtol=0., atol=1e-12)
    return {'gate_mean_abs': float(np.mean(np.abs(gs))), 'value_mean_abs': float(np.mean(np.abs(us))),
            'net_mean_abs': float(np.mean(np.abs(delta))), 'gate_rho_target': rho(gs, truth),
            'value_rho_target': rho(us, truth), 'opposite_sign_terms': int(np.count_nonzero(gs*us < 0)),
            'net_rho_target': rho(delta, truth)}, gs, us


def uncertainty(p_before, p_after, y, frames):
    rng = np.random.default_rng(METHOD['seed'])
    index = np.concatenate([rng.choice(np.flatnonzero(frames == label), size=(METHOD['bootstrap_n'], int((frames == label).sum())))
                            for label in ('museum', 'field')], axis=1)
    yr, before, after = [rankdata(p[index], axis=1) for p in (y, p_before, p_after)]
    for rank in (yr, before, after):
        rank -= rank.mean(axis=1, keepdims=True)
    def win(v):
        return (yr*v).sum(axis=1) / (np.linalg.norm(yr, axis=1)*np.linalg.norm(v, axis=1))
    gain = win(before)-win(after)
    assert np.isfinite(gain).all()
    return {'draws': len(gain), 'gain_ci95_descriptive': np.quantile(gain, [.025, .975]).tolist(),
            'positive_draw_fraction': float(np.mean(gain > 0)), 'scope': 'fixed observed predictions with overlapping training folds'}


def main():
    plan, registered = read(OUTPUT / 'protocol.json'), read(OUTPUT / 'registration.json')
    choice = plan['analysis']['selection']
    if (registered['id'] != RUN or registered['state'] != 'running' or registered['plan_sha'] != digest(plan)
            or registered['decision'] != 'analysis_only' or plan['analysis']['code_sha256'] != file_sha(Path(__file__))
            or plan['analysis']['scoring_sha256'] != digest(METHOD)
            or any(file_sha(RAW / name) != sha for name, sha in choice['source_inputs'].items())):
        raise ValueError('authorized CPU analysis and source hashes do not match')
    facts, y, technical, geometry, x, projected, _ = load_captures(RAW)
    assert len(y) == 32 and technical.all() and len({r['family_id'] for r in facts}) == 32
    frames = np.array([r['frame'] for r in facts])
    text = np.asarray([r['text_features'] for r in facts], dtype=np.float64)
    truth_gu = np.asarray([r['native_gu'] for r in facts], dtype=np.float64)
    gu = {layer: projected['earlier_gu_bf16'][:, i, :] for i, layer in enumerate(LAYERS[:3])}
    gu[38] = np.column_stack((projected['b38_g_bf16'][:, TARGET_UNIT], projected['b38_u_bf16'][:, TARGET_UNIT]))
    gu[39] = truth_gu
    products = {layer: projected['earlier_product_bf16'][:, i] for i, layer in enumerate(LAYERS[:3])}
    products[38], products[39] = projected['b38_product_bf16'][:, TARGET_UNIT], y
    gates = {layer: values[:, 0]*expit(values[:, 0]) for layer, values in gu.items()}
    rms = {layer: np.array([r['layer_rms'][str(layer)] for r in facts]) for layer in LAYERS[:-1]}
    layers, predictions, fitted = {}, {}, {}
    for layer in LAYERS:
        g, u = gu[layer].T
        gate, product = gates[layer], products[layer]
        entry = {'G': describe(g), 'U': describe(u), 'gate': describe(gate), 'product': describe(product),
                 'G_vs_native_G': rho(g, truth_gu[:, 0]), 'U_vs_native_U': rho(u, truth_gu[:, 1]),
                 'G_vs_native_product': rho(g, y), 'U_vs_native_product': rho(u, y),
                 'gate_vs_native_product': rho(gate, y), 'product_vs_native_product': rho(product, y),
                 'product_sign_agreement': int(np.count_nonzero(np.sign(product) == np.sign(y))),
                 'G_turning_interval_low_side': int(np.count_nonzero(g < -1.2784645428)),
                 'rho_product_by_frame': {f: rho(product[frames == f], y[frames == f]) for f in ('museum', 'field')},
                 'product_float64_difference_max': float(np.max(np.abs(gate*u-product)))}
        layers[str(layer)] = entry
        if layer == 39:
            continue  # This is the target itself, never a predictor.
        base = np.column_stack((text, rms[layer]))
        extras = {'text_rms': [], 'G': [g], 'U': [u], 'gate': [gate], 'G_U': [g, u],
                  'gate_U': [gate, u], 'product': [product]}
        for name, cols in extras.items():
            key = f'B{layer}_{name}'
            predictions[key] = lofo(np.column_stack((base, *cols)) if cols else base, y)
            fitted[key] = score_predictions(predictions[key], y, frames)
    archived = read(RAW / 'conclusion.json')['scores']
    for layer in LAYERS[:-1]:
        assert abs(fitted[f'B{layer}_product']['rho'] - archived[f'b{layer}_gu']['spearman']) < 1e-12

    # Cross the layer which supplies RMS with the layer which supplies a product.
    for base in (28, 38):
        for product in (28, 38):
            key = f'RMS{base}_P{product}'
            predictions[key] = lofo(np.column_stack((text, rms[base], products[product])), y)
            fitted[key] = score_predictions(predictions[key], y, frames)
    common = np.column_stack((text, rms[38]))
    swaps = {}
    for g_layer in (28, 38):
        for u_layer in (28, 38):
            values = gates[g_layer]*gu[u_layer][:, 1]
            key = f'gate{g_layer}_U{u_layer}'
            predictions[key] = lofo(np.column_stack((common, values)), y)
            swaps[key] = {'raw_rho': rho(values, y), **score_predictions(predictions[key], y, frames)}
    delta, g_change, u_change = delta_identity(gates[28], gu[28][:, 1], gates[38], gu[38][:, 1], y)

    # Isolate the observed endpoint change into the dot numerator and RMS factor.
    arrays = []
    for i in range(4):
        with np.load(RAW / f'native-{i:02d}.npz', allow_pickle=False) as original:
            arrays.append(unbits(np.stack([original['b38_last_bf16'], original['b39_post_attention_bf16']], axis=1)).astype(np.float64))
    states = np.concatenate(arrays)
    gamma = unbits(geometry['normalization_bf16']).astype(np.float64)
    weights = unbits(geometry['target_weights_bf16']).astype(np.float64)
    numerator = (states*gamma) @ weights.T
    factor = 1 / np.sqrt(np.mean(states**2, axis=-1) + float(geometry['normalization_eps']))
    shadow = numerator*factor[:, :, None]
    write_term = (numerator[:, 1] - numerator[:, 0])*(factor[:, 1] + factor[:, 0])[:, None]/2
    norm_term = (numerator[:, 1] + numerator[:, 0])*(factor[:, 1] - factor[:, 0])[:, None]/2
    assert np.allclose(shadow[:, 1]-shadow[:, 0], write_term+norm_term, rtol=0, atol=1e-12)
    transition = {name: {'mean_abs_residual_numerator': float(np.mean(np.abs(write_term[:, i]))),
                         'mean_abs_rms_factor': float(np.mean(np.abs(norm_term[:, i]))),
                         'mean_abs_observed_bf16_endpoint_delta': float(np.mean(np.abs(gu[39][:, i]-gu[38][:, i]))),
                         'max_abs_analytic_minus_archived': float(np.max(np.abs(shadow[:, :, i]-np.column_stack((gu[38][:, i], gu[39][:, i])))))}
                  for i, name in enumerate(('G', 'U'))}
    before, after = predictions['B28_product'], predictions['B38_product']
    yp, rank_before, rank_after = [rankdata(p) for p in (y, before, after)]
    ranking_errors = abs(rank_after-yp) - abs(rank_before-yp)
    result = {'n': len(y), 'new_model_forwards': 0, 'layers': layers, 'fold_predictions': fitted,
              'crossed_products': swaps, 'b28_to_b38_product_change': delta, 'b38_to_native_analytic_change': transition,
              'paired_b28_gain': uncertainty(before, after, y, frames),
              'b28_closer_rank_rows': int(np.count_nonzero(ranking_errors > 0)),
              'b38_closer_rank_rows': int(np.count_nonzero(ranking_errors < 0)),
              'source_run_id': choice['source_run_id'], 'source_receipt_sha256': choice['source_receipt_sha256'],
              'scope': METHOD['scope']}
    rows = []
    for i, fact in enumerate(facts):
        rows.append({name: fact[name] for name in ('case_id', 'family_id', 'frame', 'truth', 'position', 'input_token_id')}
                    | {'observed_projections': {str(layer): {'G': float(gu[layer][i, 0]), 'U': float(gu[layer][i, 1]),
                        'SiLU_G_fp64': float(gates[layer][i]), 'product_bf16': float(products[layer][i])} for layer in LAYERS},
                        'fold_predictions': {k: float(p[i]) for k, p in predictions.items()}, 'rank_before': float(rank_before[i]),
                        'rank_after': float(rank_after[i]), 'target_rank': float(yp[i]), 'b28_advantage_in_abs_rank_error': float(ranking_errors[i]),
                        'b28_to_b38_fp64_gate_term': float(g_change[i]), 'b28_to_b38_fp64_value_term': float(u_change[i]),
                        'b38_to_b39_dot_term': write_term[i].tolist(), 'b38_to_b39_rms_term': norm_term[i].tolist()})
    save(OUTPUT / 'case_results.json', rows)
    save(OUTPUT / 'conclusion.json', result)
    print({layer: {k: v[k] for k in ('G_vs_native_G', 'U_vs_native_U', 'product_vs_native_product')}
           for layer, v in layers.items()}, flush=True)
    print(f'Archived BF16 fields preserved. B28 and B38 reproduced on {len(y)} families; zero model forwards.', flush=True)


if __name__ == '__main__':
    main()
