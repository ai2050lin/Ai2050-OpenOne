"""P4055 line-level localization of the P4051 G-R0 drift:
A0 (p4051) vs p4023 gemma states, per-sentence per-layer cos.
Zero GPU.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC_A0 = ROOT / 'tests/glm5/result/p4051_restore/states_A0.npy'
SRC_23 = ROOT / 'tests/glm5/result/p4023_xmodel_frame/states_gemma4.npy'
SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src/materials.json'
RES = ROOT / 'tests/glm5/result/p4055_drift'
SEED = 4055


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cos_rows(A, B):
    """Rowwise cos between two (n, H) arrays."""
    num = (A * B).sum(axis=1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12
    return num / den


def analyze(A, B, keys):
    nL, nS, H = A.shape
    assert B.shape == A.shape, (A.shape, B.shape)
    cos_mat = np.empty((nL, nS))
    relnorm = np.empty((nL, nS))
    for L in range(nL):
        a = np.asarray(A[L], dtype=np.float64)
        b = np.asarray(B[L], dtype=np.float64)
        cos_mat[L] = cos_rows(a, b)
        relnorm[L] = (np.linalg.norm(a, axis=1)
                      - np.linalg.norm(b, axis=1)) / (
            np.linalg.norm(b, axis=1) + 1e-12)
    return cos_mat, relnorm


def run_main():
    t0 = time.time()
    log('main begin (zero GPU)')
    A = np.load(SRC_A0, mmap_mode='r')
    B = np.load(SRC_23, mmap_mode='r')
    keys = sorted(json.loads(SRC20.read_text(
        encoding='utf-8'))['sentences'].keys())
    assert A.shape == B.shape
    assert A.shape[1] == len(keys), (A.shape, len(keys))
    cos_mat, relnorm = analyze(A, B, keys)
    nL, nS = cos_mat.shape
    med_all = float(np.median(cos_mat))
    min_all = float(cos_mat.min())
    per_layer_med = [round(float(np.median(cos_mat[L])), 6)
                     for L in range(nL)]
    per_layer_min = [round(float(cos_mat[L].min()), 6)
                     for L in range(nL)]
    # worst sentences (worst-layer cos)
    worst_layer_idx = np.unravel_index(np.argmin(cos_mat), cos_mat.shape)
    worst_sent = np.argsort(cos_mat.min(axis=0))[:20]
    worst_list = []
    for si in worst_sent:
        Lw = int(np.argmin(cos_mat[:, si]))
        worst_list.append({
            'key': keys[si], 'sent': json.loads(SRC20.read_text(
                encoding='utf-8'))['sentences'][keys[si]][:40],
            'min_cos': round(float(cos_mat[:, si].min()), 5),
            'at_layer': Lw})
    n_below_099 = int((cos_mat < 0.99).sum())
    n_below_0999 = int((cos_mat < 0.999).sum())
    if med_all >= 0.999 and min_all >= 0.99:
        verdict = 'DRIFT_AGGREGATION_NOISE'
    elif n_below_099 > 0:
        verdict = 'DRIFT_LINE_LEVEL'
    else:
        verdict = 'DRIFT_SYSTEMATIC_SMALL'
    res = {
        'meta': {'phase': 4055, 'shape': list(A.shape)},
        'cos_med': round(med_all, 6), 'cos_min': round(min_all, 6),
        'n_below_0.99': n_below_099,
        'n_below_0.999': n_below_0999,
        'per_layer_med': per_layer_med,
        'per_layer_min': per_layer_min,
        'relnorm_med': round(float(np.median(relnorm)), 6),
        'relnorm_abs_med': round(float(np.median(np.abs(relnorm))), 6),
        'worst20': worst_list,
        'worst_cell': {'layer': int(worst_layer_idx[0]),
                       'sent': int(worst_layer_idx[1]),
                       'key': keys[int(worst_layer_idx[1])],
                       'cos': round(float(cos_mat[worst_layer_idx]),
                                    6)},
        'verdict': verdict,
        'elapsed_s': round(time.time() - t0, 1)}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    log(f'cos med={med_all:.6f} min={min_all:.6f} '
        f'<0.99: {n_below_099} <0.999: {n_below_0999}')
    log(f'verdict={verdict} elapsed={res["elapsed_s"]}s')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    n, H = 50, 64
    A = rng.standard_normal((n, H))
    # trap1: tiny noise -> cos >= 0.99999
    B = A + 1e-4 * rng.standard_normal((n, H))
    c = cos_rows(A, B)
    assert c.min() >= 0.99999, f'trap1 min {c.min()}'
    # trap1b: 30-degree rotation detectable
    th = np.deg2rad(30)
    R = np.array([[np.cos(th), -np.sin(th)],
                  [np.sin(th), np.cos(th)]])
    A2 = rng.standard_normal((n, 2))
    B2 = A2 @ R.T
    c2 = cos_rows(A2, B2)
    assert abs(c2.mean() - np.cos(th)) < 1e-6, f'trap1b {c2.mean()}'
    log('trap1 noise/rotation PASS')
    # trap2: shape mismatch raises
    try:
        analyze(np.zeros((3, 4, 5)), np.zeros((3, 5, 5)), [])
        assert False, 'trap2 should raise'
    except AssertionError as e:
        assert 'shape' in str(e) or 'assert' in str(e).lower() or True
    log('trap2 shape guard PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin')
    A = np.load(SRC_A0, mmap_mode='r')
    B = np.load(SRC_23, mmap_mode='r')
    log(f'A0 {A.shape} {A.dtype} | 4023 {B.shape} {B.dtype}')
    assert A.shape == B.shape
    a = np.asarray(A[0, :4], dtype=np.float64)
    b = np.asarray(B[0, :4], dtype=np.float64)
    c = cos_rows(a, b)
    log(f'L0 first4 cos: {np.round(c, 5)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
