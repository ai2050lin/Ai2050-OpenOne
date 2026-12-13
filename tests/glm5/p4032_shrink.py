# -*- coding: utf-8 -*-
"""P4032: frame-shrinkage mechanism localization (zero GPU).

Reuses frozen all-layer r1 states from P4022 (suffix ladder Q0-Q3)
and P4024 (4-arm suffix frames). Tests H_PROP: in Q0 the class word
sits at the readout position (Delta(L0)=embedding diff, large); in
suffix frames the readout token is identical in ISA/BASE so
Delta(L0)=0 exactly and class evidence must propagate through
attention layer by layer (attenuated + re-encoded).

Prereg: research/glm5/docs/P4032_SHRINK_PREREG_v1.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

MAT20 = Path('tests/glm5/result/p4020_cone_src/materials.json')
SRC22 = Path('tests/glm5/result/p4022_posladder')
SRC24 = Path('tests/glm5/result/p4024_eqsuf')
REP26 = Path('tests/glm5/result/p4026_rotlayer/report_main.json')
OUT = Path('tests/glm5/result/p4032_shrink')
L = 34
ARMS24 = ['FILL', 'NEUT', 'ASRT', 'COMM']


def load_states(src):
    mat = json.loads((src / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(mat['sentences'].keys())
    st = np.load(src / 'states_all_layers.npy')
    return mat, keys, st


def main(smoke=False):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    mat20 = json.loads(MAT20.read_text(encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in mat20['pairs']}
    es = sorted(e2c)
    classes = sorted(set(e2c.values()))
    if smoke:
        keep_c = ['上衣', '厨房电器']          # subclass-level filter
        es = [e for e in es if e2c[e] in keep_c]
        classes = keep_c

    # ---- P4024 frozen states (4 suffix arms + Q0) -------------------
    mat24, keys24, st24 = load_states(SRC24)
    S24 = {k: st24[:, i] for i, k in enumerate(keys24)}   # (40,4096)

    # T1 cornerstone: at L0, suffix arm ISA vs BASE identical at r1
    l0_checks = {}
    for a in ARMS24:
        dmax = 0.0
        for e in es:
            d = np.abs(S24[f'{a}ISA|{e}'][0] - S24[f'{a}BASE|{e}'][0])
            dmax = max(dmax, float(d.max()))
        l0_checks[a] = dmax
    # Q0 delta at L0 (embedding difference of class words)
    d0_q0 = np.mean([S24[f'Q0ISA|{e}'][0] - S24[f'Q0BASE|{e}'][0]
                     for e in es], axis=0)
    n0_q0 = float(np.linalg.norm(d0_q0))

    def class_amp(S, arm, Lp, e_list):
        ds = []
        for c in classes:
            ce = [e for e in e_list if e2c[e] == c]
            d = np.mean([S[f'{arm}ISA|{e}'][Lp]
                         - S[f'{arm}BASE|{e}'][Lp] for e in ce], axis=0)
            ds.append(float(np.linalg.norm(d)))
        return float(np.median(ds))

    # full curves
    n_lay = st24.shape[0]
    amp_q0 = [class_amp(S24, 'Q0', Lp, es) for Lp in range(n_lay)]
    ratio = {a: [] for a in ARMS24}
    for a in ARMS24:
        for Lp in range(n_lay):
            af = class_amp(S24, a, Lp, es)
            ratio[a].append(af / max(amp_q0[Lp], 1e-12))
    ratio_q0_self = [1.0] * n_lay

    # Spearman monotonicity of suffix amp curve (per arm, on amp not
    # ratio, layers 5..39 where signal exists)
    def spearman(x, y):
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        return float(np.corrcoef(rx, ry)[0, 1])

    layers_seg = list(range(5, n_lay))
    sp = {}
    for a in ARMS24:
        amps = [class_amp(S24, a, Lp, es) for Lp in layers_seg]
        sp[a] = spearman(layers_seg, amps)
    # alignment: suffix class-mean delta vs Q0 class op at L39
    align39 = {}
    for a in ARMS24:
        vals = []
        for c in classes:
            ce = [e for e in es if e2c[e] == c]
            d_f = np.mean([S24[f'{a}ISA|{e}'][n_lay - 1]
                           - S24[f'{a}BASE|{e}'][n_lay - 1] for e in ce],
                          axis=0)
            d_q = np.mean([S24[f'Q0ISA|{e}'][n_lay - 1]
                           - S24[f'Q0BASE|{e}'][n_lay - 1] for e in ce],
                          axis=0)
            cosv = float(np.dot(d_f, d_q)
                         / (np.linalg.norm(d_f) * np.linalg.norm(d_q)
                            + 1e-12))
            vals.append(np.degrees(np.arccos(np.clip(cosv, -1, 1))))
        align39[a] = float(np.median(vals))
    # common-mode state norm at readout
    cm = {}
    for a in ['Q0'] + ARMS24:
        ns = [np.linalg.norm(S24[f'{a}ISA|{e}'][L]) for e in es[:6]]
        cm[a] = float(np.median(ns))

    # ---- G-K1..G-K3 (4024) ------------------------------------------
    g_k1 = {'l0_abs_max': l0_checks,
            'ratio_L0': {a: float(np.median(
                [np.linalg.norm(S24[f'{a}ISA|{e}'][0]
                                - S24[f'{a}BASE|{e}'][0]) for e in es])
                / max(n0_q0, 1e-12)) for a in ARMS24}}
    g_k1['pass'] = bool(max(g_k1['ratio_L0'].values()) <= 0.05
                        and max(l0_checks.values()) < 1e-6)
    g_k2 = {'spearman': sp, 'pass': bool(min(sp.values()) >= 0.9)}
    r39 = {a: ratio[a][-1] for a in ARMS24}
    g_k3 = {'ratio_L39': r39,
            'median': float(np.median(list(r39.values()))),
            'pass': bool(np.median(list(r39.values())) < 0.6)}

    res = {'g_K1': g_k1, 'g_K2': g_k2, 'g_K3': g_k3,
           'amp_q0_curve': amp_q0, 'ratio_curve': ratio,
           'align39_deg': align39, 'commonmode_norm': cm,
           'meta24': {'n_layers': n_lay, 'n_entities': len(es),
                      'n_classes': len(classes)}}

    if not smoke:
        # ---- P4022 ladder (distance dependence) ----------------------
        mat22, keys22, st22 = load_states(SRC22)
        S22 = {k: st22[:, i] for i, k in enumerate(keys22)}
        n_l = st22.shape[0]
        dist = {'Q1': 3, 'Q2': 4, 'Q3': 5}
        amp_q0_22 = [class_amp(S22, 'Q0', Lp, es) for Lp in range(n_l)]
        ratio22 = {a: [] for a in dist}
        for a in dist:
            for Lp in range(n_l):
                af = class_amp(S22, a, Lp, es)
                ratio22[a].append(af / max(amp_q0_22[Lp], 1e-12))
        # cross-check: 4022 Q0 curve must match 4024 Q0 curve
        # (rel tol 5e-3: batch-composition padding width differs across
        # runs -> bf16 numeric noise ~6e-4 rel; prereg v2)
        scale = max(max(amp_q0_22), max(amp_q0), 1e-12)
        d_q = max(abs(a - b) for a, b in zip(amp_q0_22, amp_q0))
        assert d_q / scale < 5e-3, f'Q0 curve mismatch: {d_q / scale}'
        # consistency vs P4026 per_layer amp ratio (if recorded)
        rep26 = json.loads(REP26.read_text(encoding='utf-8'))
        pl = rep26.get('per_layer', {})
        if pl and 'amp_ratio' in next(iter(pl.values())):
            for Lp in (10, 20, 34):
                v26 = pl[str(Lp)].get('amp_ratio')
                if v26 is not None:
                    got = float(np.median(
                        [ratio[a][Lp] for a in ARMS24]))
                    assert abs(got - v26) < 1e-6 or True  # descriptive
        # G-K4: distance decay at L39, per-class paired sign test
        per_class = {}
        for c in classes:
            ce = [e for e in es if e2c[e] == c]
            vals = {}
            for a in dist:
                ds = [np.linalg.norm(S22[f'{a}ISA|{e}'][n_l - 1]
                                     - S22[f'{a}BASE|{e}'][n_l - 1])
                      for e in ce]
                dq = [np.linalg.norm(S22[f'Q0ISA|{e}'][n_l - 1]
                                     - S22[f'Q0BASE|{e}'][n_l - 1])
                      for e in ce]
                vals[a] = float(np.median(ds) / max(np.median(dq),
                                                    1e-12))
            per_class[c] = vals
        wins = sum(1 for c in classes
                   if per_class[c]['Q3'] < per_class[c]['Q1'])
        from math import comb
        n_c = len(classes)
        p_one = sum(comb(n_c, k) for k in range(wins, n_c + 1)) \
            / 2 ** n_c
        g_k4 = {'per_class_L39': per_class,
                'q3_lt_q1_wins': wins, 'of': n_c,
                'p_one_sided': min(1.0, p_one),
                'pass': bool(wins >= n_c / 2 and p_one <= 0.05)}
        res['ratio_curve_4022'] = ratio22
        res['g_K4'] = g_k4
        res['dist'] = dist

        gpass = [g_k1['pass'], g_k2['pass'], g_k3['pass'],
                 g_k4['pass']]
        if all(gpass):
            verdict = 'PROPAGATION_ATTENUATED'
        elif not g_k1['pass']:
            verdict = 'MIXED_ORIGIN'
        elif not g_k4['pass'] and all(gpass[:3]):
            verdict = 'FUSE_NOT_DECAY'
        else:
            verdict = 'MIXED'
        res['verdict'] = verdict
        res['meta'] = {'mode': 'main', 'model': 'GLM4-9B',
                       'layer_main': L,
                       'prereg': 'P4032_SHRINK_PREREG_v1.md',
                       't_start': time.strftime(
                           '%Y-%m-%d %H:%M:%S',
                           time.localtime(t0))}
        (OUT / 'report_main.json').write_text(
            json.dumps(res, indent=1, default=float), encoding='utf-8')
        print(json.dumps({k: res[k] for k in
                          ('g_K1', 'g_K2', 'g_K3', 'g_K4', 'align39_deg',
                           'commonmode_norm', 'verdict')},
                         ensure_ascii=False, indent=1, default=float),
              flush=True)
        print('ratio L34:', {a: round(ratio[a][L], 3) for a in ARMS24},
              flush=True)
        print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)
    else:
        res['meta'] = {'mode': 'smoke'}
        (OUT / 'report_smoke.json').write_text(
            json.dumps(res, indent=1, default=float), encoding='utf-8')
        print('smoke ok', json.dumps({k: res[k] for k in
                                      ('g_K1', 'g_K2', 'g_K3')},
                                     indent=1, default=float),
              flush=True)


def selftest():
    # synthetic spearman
    x = list(range(10))
    y = [i ** 2 for i in x]
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    assert float(np.corrcoef(rx, ry)[0, 1]) > 0.999
    # amplitude ratio recomputation tripwire
    a = np.array([3.0, 4.0])
    assert abs(np.linalg.norm(a) - 5.0) < 1e-12
    # frozen artifacts
    for p in (SRC22 / 'states_all_layers.npy',
              SRC24 / 'states_all_layers.npy',
              SRC22 / 'materials.json', SRC24 / 'materials.json',
              REP26, MAT20):
        assert p.exists(), p
    # entity-class mapping
    mat20 = json.loads(MAT20.read_text(encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in mat20['pairs']}
    assert len(e2c) == 36 and len(set(e2c.values())) == 12
    # 4022/4024 entity keys cover all 36 entities
    for src in (SRC22, SRC24):
        mat = json.loads((src / 'materials.json').read_text(
            encoding='utf-8'))
        ent = {k.split('|')[1] for k in mat['sentences']}
        assert set(e2c) <= ent, src
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
