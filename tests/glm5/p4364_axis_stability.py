# P4364 — 主轴跨帧/跨实体稳定性（PREREG v1, 2026-12-16 22:08 冻结）
# 零 GPU：U_src 主轴跨生成步帧 + 跨实体 LOO/split-half + 类对轴闭合。
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import numpy as np  # noqa: E402

import p4319_m2_xmaterial as P19  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4364_axis_stability')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P31_RES = os.path.join(HERE, 'result', 'p4314_m2_subspace_race')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4364_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)

G_FRAME = 0.90
G_ENT = 0.95
ANCHOR_TOL = 1e-6
N_STEPS = 5
N_ENT = 26
N_PAIR = 6
CLS_WORDS = ['水果', '动物', '家电']
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def pca3(D):
    """Top-3 right singular vectors of D (rows=3)."""
    return np.linalg.svd(D, full_matrices=False)[2][:3]


def abs_cos(a, b):
    return float(abs(np.dot(a, b)))


def principal_angles(U1, U2):
    s = np.linalg.svd(U1 @ U2.T, compute_uv=False)
    return np.arccos(np.clip(s, -1.0, 1.0))


def loo_pca1_cos(D):
    """LOO-entity PCA1 vs full PCA1, returns per-fold |cos|."""
    U_full = pca3(D)[0]
    rows_per_ent = D.shape[0] // N_ENT
    out = []
    for j in range(N_ENT):
        keep = np.ones(D.shape[0], bool)
        keep[j::N_ENT] = False
        U_j = pca3(D[keep])[0]
        out.append(abs_cos(U_j, U_full))
    return out


def split_half_cos(D, seed):
    """Split-half entity PCA1 mutual |cos|."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N_ENT)
    rows_per_ent = D.shape[0] // N_ENT
    idx = []
    for j in perm:
        idx.append((np.arange(rows_per_ent) * N_ENT + j))
    idx = np.concatenate(idx)
    Dp = D[idx]
    half = Dp.shape[0] // 2
    U_a = pca3(Dp[:half])[0]
    U_b = pca3(Dp[half:2 * half])[0]
    return abs_cos(U_a, U_b)


def selftest():
    assert G_FRAME == 0.90 and G_ENT == 0.95 and ANCHOR_TOL == 1e-6
    assert N_STEPS == 5 and N_ENT == 26 and N_PAIR == 6
    # trap-1: PCA recovery on synthetic low-rank data
    rng = np.random.default_rng(5)
    u = rng.standard_normal(64)
    u /= np.linalg.norm(u)
    D = np.outer(rng.standard_normal(200), u) + 0.01 * rng.standard_normal(
        (200, 64))
    U = pca3(D)
    assert abs_cos(U[0], u) > 0.999, abs_cos(U[0], u)
    # trap-2: LOO on clean low-rank stays ~1
    cos_list = loo_pca1_cos(D)
    assert min(cos_list) > 0.999, min(cos_list)
    # trap-3: principal angles self-identity (singular-value口径, arccos
    # is ill-conditioned near 1)
    Uo = np.linalg.qr(rng.standard_normal((64, 3)))[0].T
    s = np.linalg.svd(Uo @ Uo.T, compute_uv=False)
    assert np.abs(s - 1.0).max() < 1e-9
    # trap-4: materials exist, shapes match
    for mdl, dim in (('qwen', 5120), ('gemma', 2560)):
        z = np.load(os.path.join(P31_RES, f'states_{mdl}.npz'))
        assert z['H_r'].shape == (1248, dim) and z['H_d'].shape == (
            1248, dim)
        for si in range(N_STEPS):
            zz = np.load(os.path.join(
                P38_RES, f'states_{mdl}_step{si}.npz'))
            assert zz['Hr'].shape == (156, dim)
        raw = np.load(os.path.join(P40_RES, f'raw_{mdl}.npz'))
        assert len(raw['ks']) == 156
        assert set(np.unique(raw['ks'])) <= {0, 1, 2}
    # trap-5: frozen U_src recompute anchor (G-ANCHOR precondition)
    for mdl in ('qwen', 'gemma'):
        U_fr, _ = P19.source_subspaces(mdl, P19.LAYERS_BY_MODEL[mdl] - 1)
        z = np.load(os.path.join(P31_RES, f'states_{mdl}.npz'))
        U_rc = pca3(z['H_d'].astype(np.float64)
                    - z['H_r'].astype(np.float64))
        for k in range(3):
            assert abs_cos(U_rc[k], U_fr[k]) >= 1.0 - ANCHOR_TOL, (mdl, k)
    log('selftest PASS')


def main(model):
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_fr, _ = P19.source_subspaces(model, last)
    raw = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw['ks'].astype(np.int64)
    kd = raw['kd'].astype(np.int64)

    # G-ANCHOR in main as well (explicit gate record)
    z31 = np.load(os.path.join(P31_RES, f'states_{model}.npz'))
    U_rc = pca3(z31['H_d'].astype(np.float64)
                - z31['H_r'].astype(np.float64))
    anchor_dev = max(1.0 - abs_cos(U_rc[k], U_fr[k]) for k in range(3))
    if anchor_dev > ANCHOR_TOL:
        raise RuntimeError(f'G-ANCHOR FAIL dev={anchor_dev}')

    # A. cross-frame: per-step PCA3 vs frozen U_src
    frame_tab = {}
    align_mats = []
    specs = []
    for si in range(N_STEPS):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        U_s = pca3(D)
        C = np.abs(U_s @ U_fr.T)
        align_mats.append(C)
        sv = np.linalg.svd(D, compute_uv=False)
        specs.append([round(float(x), 1) for x in sv[:6]])
        frame_tab[si] = dict(
            cos_pca1=round(abs_cos(U_s[0], U_fr[0]), 4),
            cos_pca2=round(abs_cos(U_s[1], U_fr[1]), 4),
            cos_pca3=round(abs_cos(U_s[2], U_fr[2]), 4),
            align_matrix=[[round(float(x), 4) for x in row] for row in C],
            spec_top6=specs[-1])
        log(f'step {si}: cos1={frame_tab[si]["cos_pca1"]} '
            f'cos2={frame_tab[si]["cos_pca2"]} '
            f'cos3={frame_tab[si]["cos_pca3"]}')
    # principal angles (cross-Gram口径) step0 vs frozen
    z0 = np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
    D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
    U0 = pca3(D0)
    pa0 = [round(float(a), 2) for a in
           np.degrees(principal_angles(U0, U_fr))]

    # B. cross-entity: LOO + split-half on each step
    ent_tab = {}
    for si in range(N_STEPS):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        loo = loo_pca1_cos(D)
        sh = split_half_cos(D, 4364 + si)
        ent_tab[si] = dict(loo_min=round(min(loo), 4),
                           loo_med=round(float(np.median(loo)), 4),
                           loo_all=[round(x, 4) for x in loo],
                           split_half=round(sh, 4))
        log(f'step {si} ENT: loo_min={min(loo):.4f} sh={sh:.4f}')

    # C. class-pair axis alignment (P4363 attractor closure)
    pair_tab = {}
    for si in range(N_STEPS):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        Hd = z['Hd'].astype(np.float64)
        row = {}
        for p in range(N_PAIR):
            src_cls, don_cls = [(a, b) for a in CLS_WORDS
                                for b in CLS_WORDS if a != b][p]
            si_c = CLS_WORDS.index(src_cls)
            di_c = CLS_WORDS.index(don_cls)
            m = (ks == si_c) & (kd == di_c)
            cd = Hd[m].mean(0) - Hr[m].mean(0)
            cd /= np.linalg.norm(cd)
            row[f'{src_cls}->{don_cls}'] = round(abs_cos(cd, U_fr[0]), 4)
        amax = max(row, key=row.get)
        pair_tab[si] = dict(row, argmax_pair=amax,
                            argmax_cos=row[amax])
        log(f'step {si} PAIR: argmax={amax} {row}')
    # expected attractor classes (P4363): qwen axis0 +->家电(2)/-->动物(1)
    # gemma axis1 +->动物(1)/-->水果(0)
    attractor = {'qwen': ('家电', '动物'), 'gemma': ('动物', '水果')}[model]
    exp_pairs = {f'{a}->{b}' for a in attractor for b in CLS_WORDS
                 if b != a}

    g_frame = all(frame_tab[si]['cos_pca1'] >= G_FRAME
                  for si in range(N_STEPS))
    g_ent = all(ent_tab[si]['loo_min'] >= G_ENT for si in range(N_STEPS))
    verdict = ('AXIS_' + ('FRAME_STABLE' if g_frame else 'FRAME_DIVERGENT')
               + '_' + ('ENT_ROBUST' if g_ent else 'ENT_FRAGILE'))

    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(G_FRAME=G_FRAME, G_ENT=G_ENT,
                         anchor_dev=float(anchor_dev),
                         g_frame=bool(g_frame), g_ent=bool(g_ent)),
               frame=frame_tab, entity=ent_tab, pair_axis=pair_tab,
               step0_principal_angles_deg=pa0,
               attractor_classes=list(attractor),
               expected_pairs=sorted(exp_pairs))
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA, ks=ks, kd=kd,
                        align=np.array(align_mats),
                        specs=np.array(specs))
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
    log(f'VERDICT {model} = {verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    ap.add_argument('--model', default='qwen', choices=['qwen', 'gemma'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main(a.model)
    print('SCRIPT_EXIT=0', flush=True)
