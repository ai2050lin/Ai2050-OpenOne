# -*- coding: utf-8 -*-
"""P4272 blind-prediction GPU test (directional-semantics dichotomy).

P4271 froze a blind prediction from the zero-GPU readout-signature
census: REMOVING Vpr3 at L31 (dose 1) must RAISE the 家电 family
margin (injection signature S = -11.199, extremal pair). This phase
runs the frozen predictions on GPU with the P4269 forward_gain
operator verbatim:

  removal:  h31' = h31 - (h31@u) u      (Q=[u], dose=1)
  injection:h31' = h31 + (h31@u) u      (v_res=u, alpha=1)

on the natural A0 background, 36-entity cloze margins (P4264
margins_of). Arms: rem/inj x {Vpr3, Vsh4, Vpr1, rand13} + A0 anchor.
Predictions (frozen P4271 census S values):
  rem_Vpr3 家电 +11.199 | rem_Vsh4 乐器 +6.971 |
  rem_Vpr1 家电 +8.418 乐器 +6.122 | rand |dm|<0.5 (inj = negated).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4272_blindgpu')
SEED = 4272
N_LAYERS = 34
A0_1215 = -1.8955500721931458
P4271D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4271_signature')
P4266D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4266_reset')
FAMS = ['家电', '乐器', '服装']

# frozen predictions (P4271 census; asserted against files in selftest)
PRED = {
    'rem_Vpr3': {'家电': +11.198747274575531, '乐器': +1.911034733253411,
                 '服装': +2.046675311049097},
    'rem_Vsh4': {'家电': -2.4142177143522505, '乐器': +6.971086730374513,
                 '服装': +4.412136954575291},
    'rem_Vpr1': {'家电': +8.417737232696618, '乐器': +6.121881031030457,
                 '服装': -1.6879572427692642},
    'inj_Vpr3': {'家电': -11.198747274575531, '乐器': -1.911034733253411,
                 '服装': -2.046675311049097},
    'inj_Vsh4': {'家电': +2.4142177143522505, '乐器': -6.971086730374513,
                 '服装': -4.412136954575291},
    'inj_Vpr1': {'家电': -8.417737232696618, '乐器': -6.121881031030457,
                 '服装': +1.6879572427692642},
}
SIGN_CELLS = [('Vpr3', '家电'), ('Vsh4', '乐器'),
              ('Vpr1', '家电'), ('Vpr1', '乐器')]
NOISE_STD_FROZEN = 0.017264342554400038      # P4271 single-row noise
THR = 3.0 * NOISE_STD_FROZEN                 # = 0.0518, per PREREG s4
RAND_BOUND = 0.5


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a',
              encoding='utf-8') as f:
        f.write(line + '\n')


def load_dirs(h31):
    """Directions identical to P4271 census construction."""
    import p4266_reset as P66
    keys_data = P66.load_rows()
    Vsh, Vpr = P66.build_bases(31, keys_data)
    dirs = {}
    for k in range(6):
        dirs[f'Vsh{k}'] = Vsh[k] / np.linalg.norm(Vsh[k])
        dirs[f'Vpr{k}'] = Vpr[k] / np.linalg.norm(Vpr[k])
    rng4266 = np.random.default_rng(4266)
    dirs['rand13'] = P66.ortho_rows(
        rng4266.standard_normal((1, h31.shape[1])))[0]
    return dirs


# ------------------------------------------------------------ selftest

def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: removal/injection vector antisymmetry (pre-op arithmetic)
    d = 64
    h = rng.standard_normal((5, d))
    u = rng.standard_normal(d)
    u /= np.linalg.norm(u)
    c = h @ u
    rem = h - c[:, None] * u[None, :]
    inj = h + c[:, None] * u[None, :]
    assert np.abs((rem + inj) - 2 * h).max() < 1e-10, 'trap-A antisym'
    assert np.abs(rem @ u).max() < 1e-10, 'trap-A projection zeroed'
    log('trap-A removal/injection vector arithmetic PASS')
    # trap-B: forward_gain op semantics mirror (Q removal with dose=1
    # equals h - (h@u)u for unit u; injection channel coeff pre-op)
    Q = u[None, :]
    hq = h - 1.0 * ((h @ Q.T) @ Q)
    assert np.abs(hq - rem).max() < 1e-10, 'trap-B Q-removal semantics'
    log('trap-B forward_gain op mirror PASS')
    # trap-C: frozen prediction consistency — blind pair + census values
    blind = json.load(open(os.path.join(P4271D, 'blind_predictions.json'),
                           encoding='utf-8'))
    assert blind['pair']['dir'] == 'Vpr3' and blind['pair']['fam'] == '家电'
    assert abs(blind['S_value'] - (-11.198747274575531)) < 1e-9
    assert blind['sign_pred'] == '+'
    rep = json.load(open(os.path.join(P4271D, 'report_main.json'),
                         encoding='utf-8'))
    cen = rep['results']['census']
    for arm, pred in PRED.items():
        src = cen[arm.replace('rem_', '').replace('inj_', '')]
        sgn = -1.0 if arm.startswith('rem_') else 1.0
        for g in FAMS:
            assert abs(sgn * src[g] - pred[g]) < 1e-9, \
                f'trap-C {arm} {g}'
    log('trap-C frozen predictions vs P4271 census PASS')
    # trap-D: threshold units explicit (P4269 lesson)
    assert abs(THR - 3.0 * NOISE_STD_FROZEN) < 1e-12
    assert 0.05 < THR < 0.06, f'trap-D THR={THR} not in expected band'
    log(f'trap-D threshold THR={THR:.4f} = 3 x noise_std '
        f'(margin units) PASS')
    # trap-E: rand13 reproducibility from seed 4266 (P4271 r13 recipe)
    r13 = load_dirs(np.zeros((1, 2560)))['rand13']
    assert r13.shape == (2560,) and abs(
        np.linalg.norm(r13) - 1.0) < 1e-8, 'trap-E rand13 unit'
    assert np.isfinite(r13).all()
    log('trap-E rand13 recipe PASS')
    log('selftest ALL PASS')


# --------------------------------------------------------------- smoke

def run_smoke():
    log('smoke begin (gemma, 14 prompts)')
    import torch
    from kv_bf_gemma3 import Engine
    import p4269_gainscan as P69
    import p4266_reset as P66
    model = Engine()
    t = torch
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    sub = pm[:14]
    dirs = load_dirs(np.zeros((1, 2560)))
    L0 = P69.forward_gain(model, t, sub, None, 31)
    assert np.isfinite(L0).all(), 'smoke nan'
    Lrem = P69.forward_gain(model, t, sub,
                            dirs['Vpr3'][None, :], 31, dose=1.0)
    Linj = P69.forward_gain(model, t, sub, None, 31,
                            v_res=dirs['Vpr3'], alpha=1.0)
    Ld0 = P69.forward_gain(model, t, sub, dirs['Vpr3'][None, :], 31,
                           dose=0.0)
    d_rem = float(np.abs(Lrem - L0).max())
    d_inj = float(np.abs(Linj - L0).max())
    d_d0 = float(np.abs(Ld0 - L0).max())
    assert d_rem > 0 and d_inj > 0, 'smoke arms had no effect'
    assert d_d0 == 0.0, f'smoke dose0 dev={d_d0}'
    model.close()
    log(f'smoke PASS (rem dev={d_rem:.3f}, inj dev={d_inj:.3f}, '
        f'dose0 dev={d_d0})')


# ---------------------------------------------------------------- main

def run_main():
    import torch
    from kv_bf_gemma3 import Engine
    import p4269_gainscan as P69
    import p4266_reset as P66
    t0 = time.time()
    model = Engine()
    t = torch
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    dirs = load_dirs(np.zeros((1, 2560)))

    L0 = P69.forward_gain(model, t, pm, None, 31)
    m0, ents = P69.margins_of(L0, pm, cids, e2g)
    a0 = float(np.mean(m0))
    dev = abs(a0 - A0_1215)
    log(f'anchor: a0={a0:.10f} dev_vs_1215={dev:.2e}')
    if dev >= 1e-4:
        log('ANCHOR_EVENT -> abort verdict, raw saved only')
        json.dump({'meta': {'phase': SEED}, 'a0': a0,
                   'dev': dev, 'verdict': 'ANCHOR_EVENT'},
                  open(os.path.join(RES, 'report_main.json'), 'w',
                       encoding='utf-8'))
        model.close()
        return

    fam_mask = {g: np.array([e2g[e] == g for e in ents])
                for g in FAMS}
    arms = {}
    for name, dkey in (('rem_Vpr3', 'Vpr3'), ('rem_Vsh4', 'Vsh4'),
                       ('rem_Vpr1', 'Vpr1'), ('rem_rand13', 'rand13')):
        arms[name] = dict(Q=dirs[dkey][None, :], dose=1.0,
                          v_res=None, alpha=0.0)
    for name, dkey in (('inj_Vpr3', 'Vpr3'), ('inj_Vsh4', 'Vsh4'),
                       ('inj_Vpr1', 'Vpr1'), ('inj_rand13', 'rand13')):
        arms[name] = dict(Q=None, dose=0.0, v_res=dirs[dkey],
                          alpha=1.0)

    results = {'ents': ents, 'm0': m0.tolist(), 'a0': a0,
               'dev_vs_1215': dev, 'thr': THR, 'arms': {}}
    for an, spec in arms.items():
        La = P69.forward_gain(model, t, pm, spec['Q'], 31,
                              dose=spec['dose'], v_res=spec['v_res'],
                              alpha=spec['alpha'])
        ma, _ = P69.margins_of(La, pm, cids, e2g)
        assert ma.shape == (36,) and np.isfinite(ma).all(), f'trap {an}'
        dm = ma - m0
        results['arms'][an] = {
            'dm': dm.tolist(),
            **{f'{g}': float(dm[fam_mask[g]].mean()) for g in FAMS}}
        log(f'{an}: ' + ' '.join(
            f'{g}={results["arms"][an][g]:+.4f}' for g in FAMS))
        del La
    model.close()

    # ---- raw BEFORE gates (P4265 lesson)
    json.dump({'meta': {'phase': SEED}, 'results': results},
              open(os.path.join(RES, 'report_raw.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    log('raw saved')

    # ---- gates (PREREG v1 s5; units = margin, THR = 3*noise_std)
    A = results['arms']

    def cell(arm, g):
        return A[arm][g]

    rem_ok, inj_ok = True, True
    cell_detail = {}
    for dk, g in SIGN_CELLS:
        vr = cell(f'rem_{dk}', g)
        vi = cell(f'inj_{dk}', g)
        cell_detail[f'rem_{dk}x{g}'] = {
            'dm': vr, 'pred': PRED[f'rem_{dk}'][g],
            'sign_ok': vr > 0, 'sig_ok': abs(vr) > THR}
        cell_detail[f'inj_{dk}x{g}'] = {
            'dm': vi, 'pred': PRED[f'inj_{dk}'][g],
            'sign_ok': vi < 0, 'sig_ok': abs(vi) > THR}
        rem_ok &= (vr > 0 and abs(vr) > THR)
        inj_ok &= (vi < 0 and abs(vi) > THR)
    vb = cell('rem_Vpr3', '家电')
    g_blind = bool(vb > 0 and abs(vb) > THR)
    rand_max = max(abs(cell('rem_rand13', g)) for g in FAMS + [])
    rand_max = max(rand_max,
                   max(abs(cell('inj_rand13', g)) for g in FAMS))
    g_rand = bool(rand_max < RAND_BOUND)
    gates = {'G_BLIND': g_blind, 'G_REMSIGN': bool(rem_ok),
             'G_INJSIGN': bool(inj_ok), 'G_RAND': g_rand}
    if g_blind and rem_ok and inj_ok and g_rand:
        verdict = 'BLIND_SIGNATURE_CLOSED'
    elif g_blind:
        verdict = 'BLIND_PRIMARY_ONLY'
    else:
        verdict = 'BLIND_SIGNATURE_FALSIFIED'
    log(f'gates: {gates} -> {verdict}')

    # ---- secondary registration: magnitude ratio + nonlinearity
    ratios = {}
    for arm, pred in PRED.items():
        ratios[arm] = {g: (cell(arm, g) / pred[g]
                           if abs(pred[g]) > 1e-9 else None)
                       for g in FAMS}
    nonlin = {arm[4:]: {g: cell(arm, g) + cell('inj_' + arm[4:], g)
                        for g in FAMS}
              for arm in ('rem_Vpr3', 'rem_Vsh4', 'rem_Vpr1')}
    out = {'meta': {'phase': SEED}, 'gates': gates, 'verdict': verdict,
           'results': results, 'cells': cell_detail,
           'ratios_pred_over_obs': ratios, 'rem_plus_inj': nonlin,
           'rand_max': rand_max, 'elapsed': time.time() - t0}
    json.dump(out, open(os.path.join(RES, 'report_main.json'), 'w',
                        encoding='utf-8'),
              ensure_ascii=False, indent=1)
    log(f'main done {out["elapsed"]:.0f}s verdict={verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {'selftest': run_selftest, 'smoke': run_smoke,
     'main': run_main}[a.stage]()
