# -*- coding: utf-8 -*-
"""P4026: layer-wise anatomy of frame rotation (zero GPU).

Reuses the frozen P4024 all-layer states (360 sentences x 40 layers).
Computes per-layer: rotation of Delta vs Q0 frame, within-frame cone,
class-operator transfer, domain gap; onset = first layer where
rotation > 2x cone.

Prereg: research/glm5/docs/P4026_ROTLAYER_PREREG_v1.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path('tests/glm5/result/p4024_eqsuf')
OUT = Path('tests/glm5/result/p4026_rotlayer')
N_LAYERS = 40
ARMS = ('FILL', 'NEUT', 'ASRT', 'COMM')


def angle_deg(a, b):
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                              + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def mu_cos(pred, true):
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True),
                           1e-12)
    tn = true / np.maximum(np.linalg.norm(true, axis=1, keepdims=True),
                           1e-12)
    return float((pn * tn).sum(1).mean())


def load():
    mat = json.loads((SRC / 'materials.json').read_text(
        encoding='utf-8'))
    states = np.load(SRC / 'states_all_layers.npy')
    # materials.json was dumped before index was attached in p4024;
    # index = enumerate over sorted sentence keys (same construction)
    if 'index' not in mat:
        mat['index'] = {k: i for i, k in
                        enumerate(sorted(mat['sentences'].keys()))}
    assert max(mat['index'].values()) == states.shape[1] - 1
    return mat, states


def layer_stats(mat, states, es):
    e2c = {p['e']: p['c'] for p in mat['pairs']}
    classes = sorted(set(e2c[e] for e in es))
    S_idx = mat['index']
    per_layer = {}
    for L in range(N_LAYERS):
        S = {k: states[L, i] for k, i in S_idx.items()}
        D = {f'{a}|{e}': S[f'{a}ISA|{e}'] - S[f'{a}BASE|{e}']
             for a in ('Q0',) + ARMS for e in es}
        st = {}
        # rotation per arm
        for a in ARMS:
            st[f'rot_{a}'] = float(np.median(
                [angle_deg(D[f'Q0|{e}'], D[f'{a}|{e}']) for e in es]))
        # cone (Q0)
        cc = []
        for c in classes:
            ce = [e for e in es if e2c[e] == c]
            for i in range(len(ce)):
                for j in range(i + 1, len(ce)):
                    cc.append(angle_deg(D[f'Q0|{ce[i]}'],
                                        D[f'Q0|{ce[j]}']))
        st['cone'] = float(np.median(cc)) if cc else float('nan')
        # class ops + transfer (Q0) + domain gap
        ops = {}
        for c in classes:
            ce = [e for e in es if e2c[e] == c]
            ops[c] = np.mean([D[f'Q0|{e}'] for e in ce], axis=0)
        tl = [D[f'Q0|{e}'] for e in es]
        pl = [ops[e2c[e]] for e in es]
        st['transfer'] = mu_cos(np.array(pl), np.array(tl))
        # domain gap: median inter-class op angle minus cone
        inter = []
        for i in range(len(classes)):
            for j in range(i + 1, len(classes)):
                inter.append(angle_deg(ops[classes[i]],
                                       ops[classes[j]]))
        st['domgap'] = (float(np.median(inter)) - st['cone']
                        if inter else float('nan'))
        per_layer[L] = st
    return per_layer


def find_onset(per_layer, arm):
    for L in range(N_LAYERS):
        st = per_layer[L]
        if st[f'rot_{arm}'] > 2 * st['cone']:
            return L
    return N_LAYERS - 1


def main(smoke=False):
    t0 = time.time()
    mat, states = load()
    e2c = {p['e']: p['c'] for p in mat['pairs']}
    es = sorted(e2c)
    if smoke:
        keep_c = sorted(set(e2c.values()))[:3]
        es = [e for e in es if e2c[e] in keep_c]
    OUT.mkdir(parents=True, exist_ok=True)
    per_layer = layer_stats(mat, states, es)
    res = {'per_layer': {str(L): v for L, v in per_layer.items()}}
    onsets = {a: find_onset(per_layer, a) for a in ARMS}
    res['onsets'] = onsets
    onset_med = float(np.median(list(onsets.values())))
    depth = onset_med / (N_LAYERS - 1)
    res['onset_med'] = onset_med
    res['onset_depth'] = depth
    pre = [L for L in range(N_LAYERS)
           if L < min(find_onset(per_layer, a) for a in ARMS)]
    res['g_R1'] = {'onset_depth': depth, 'pass': bool(depth >= 0.5)}
    min_trans_pre = min(per_layer[L]['transfer'] for L in pre) if pre \
        else float('nan')
    res['g_R2'] = {'min_transfer_before_onset': min_trans_pre,
                   'pass': bool(min_trans_pre >= 0.8)}
    res['verdict'] = ('ROT_LATE_STRUCTURE_FIRST'
                      if res['g_R1']['pass'] and res['g_R2']['pass']
                      else 'ROT_LATE' if res['g_R1']['pass']
                      else 'ROT_EARLY')
    # consistency with 4024 report at L34 (main only: report is over
    # all 36 entities; smoke subset would trivially mismatch)
    if not smoke:
        rep24 = json.loads((SRC / 'report_main.json').read_text(
            encoding='utf-8'))
        diff = {a: abs(per_layer[34][f'rot_{a}'] -
                       rep24['rotation_med_by_arm'][a]) for a in ARMS}
        res['consistency_rot_L34_absdiff'] = diff
        assert max(diff.values()) <= 1.0, f'L34 mismatch {diff}'
    res['meta'] = {'mode': 'smoke' if smoke else 'main',
                   'n_entities': len(es), 'model': 'GLM4-9B (frozen 4024 states)',
                   'prereg': 'P4026_ROTLAYER_PREREG_v1.md',
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    tag = 'smoke' if smoke else 'main'
    (OUT / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    if not smoke:
        np.save(OUT / 'per_layer_curve.npy',
                np.array([[per_layer[L][f'rot_{a}'] for L in
                           range(N_LAYERS)] for a in ARMS]))
    show = ['onsets', 'onset_med', 'onset_depth', 'g_R1', 'g_R2',
            'verdict', 'consistency_rot_L34_absdiff']
    print(json.dumps({k: res.get(k) for k in show}, ensure_ascii=False,
                     indent=1, default=float))
    # key layers summary
    for L in (0, 8, 16, 24, 30, 34, 39):
        st = per_layer[L]
        print(f'L{L}: rot {st["rot_COMM"]:.1f} cone {st["cone"]:.1f} '
              f'transfer {st["transfer"]:.3f} domgap {st["domgap"]:.1f}',
              flush=True)
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


def selftest():
    assert abs(angle_deg(np.array([1., 0]), np.array([0., 1.])) - 90.) \
        < 0.1
    assert abs(mu_cos(np.eye(2), np.eye(2)) - 1.0) < 1e-9
    # onset finder on synthetic profile
    pl = {L: {'rot_COMM': 0.0 if L < 10 else 100.0, 'cone': 20.0,
              'transfer': 1.0, 'domgap': 10.0} for L in range(40)}
    assert find_onset(pl, 'COMM') == 10
    pl2 = {L: {'rot_COMM': 10.0, 'cone': 20.0, 'transfer': 1.0,
               'domgap': 10.0} for L in range(40)}
    assert find_onset(pl2, 'COMM') == 39
    # frozen source exists
    assert (SRC / 'states_all_layers.npy').exists()
    assert (SRC / 'materials.json').exists()
    mat, states = load()
    assert states.shape[0] == 40 and states.shape[1] == 360
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
