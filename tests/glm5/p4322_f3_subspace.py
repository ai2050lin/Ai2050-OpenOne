# -*- coding: utf-8 -*-
"""P4322 - F3 swapped-subspace localization (qwen/gemma).

PREREG v1 (frozen 2026-12-16 15:34, tests/glm5/p4322_PREREG_v1.md).

Question: is the F3 (interrogative frame) class signal carried by a
*different* low-dim subspace (swap), rather than diffuse/lost?

Part A (zero GPU, from frozen P4319 states npz):
  U_F1/U_F2/U_F3 = per-frame top-3 PCA of the delta field; angle matrix
  vs SRC; projection-energy matrix; per-frame energy curves; LOO nearest
  centroid class readout per frame.
Part B (small GPU):
  injection arms f1/f2/f3/f3p5 (patch = H_r + (H_d-H_r) @ U^T U) over all
  468 rows; base recomputed and bit-anchored against raw npz mg_base.
Gates per PREREG section 4; verdict F3SUBSPACE_*. States never re-captured.
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import p4319_m2_xmaterial as P19  # noqa: E402  (helpers; no GPU at import)

RES = os.path.join(HERE, 'result', 'p4322_f3_subspace')
os.makedirs(RES, exist_ok=True)
RACE_RES = P19.RACE_RES
LAYERS_BY_MODEL = P19.LAYERS_BY_MODEL
ENGINE_BY_MODEL = P19.ENGINE_BY_MODEL
FRAME_NAMES = P19.FRAME_NAMES
CLS_WORDS = P19.CLS_WORDS
SEED = 4322
G_F3SUFF = 0.50
G_SPEC = 0.15
G_STMTSHARE = 0.50
G_RAND = 0.10
G_DIM = 0.05
MIN_VALID = 200
CHUNK = 48

T0 = time.time()


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'console_live.log'), 'a',
              encoding='utf-8') as fh:
        fh.write(line + '\n')


def load_states(model):
    fp = os.path.join(P19.RES, f'states_{model}.npz')
    z = np.load(fp)
    H_r = z['H_r'].astype(np.float64)
    H_d = z['H_d'].astype(np.float64)
    assert H_r.shape == H_d.shape and H_r.shape[0] == 468
    assert np.isfinite(H_r).all() and np.isfinite(H_d).all()
    return H_r, H_d


def frame_slices():
    return {0: slice(0, 156), 1: slice(156, 312), 2: slice(312, 468)}


def per_frame_pcas(D):
    out = {}
    for fi, sl in frame_slices().items():
        out[fi] = np.linalg.svd(D[sl], full_matrices=False)[2][:3]
    return out


def proj_energy(D_src, U):
    P = U.T @ U
    return float(np.sum((D_src @ P.T) ** 2) / np.sum(D_src ** 2))


def loo_centroid_acc(X, labels):
    """Nearest-centroid LOO accuracy (rows of X = points)."""
    n = X.shape[0]
    uniq = np.unique(labels)
    cent = {c: X[labels == c].mean(0) for c in uniq}
    hit = 0
    for i in range(n):
        c = labels[i]
        others = labels != c
        mu = X[others & (labels == c)].mean(0) if (others & (labels == c)).any() \
            else cent[c]
        d = {u: np.linalg.norm(X[i] - mu if u == c else X[i] - cent[u])
             for u in uniq}
        pred = min(d, key=d.get)
        hit += pred == c
    return hit / n


def selftest():
    rng = np.random.default_rng(11)
    # st1 helper identities (reused from P4319)
    A = rng.standard_normal((3, 32))
    U = P19.orthonormal_rows(A)
    assert np.abs(U @ U.T - np.eye(3)).max() < 1e-10
    X = rng.standard_normal((24, 32))
    _, _, Vt = np.linalg.svd(X, full_matrices=True)
    Hr = rng.standard_normal((24, 32))
    Hd = rng.standard_normal((24, 32))
    assert np.abs(P19.patch(Hr, Hd, Vt) - Hd).max() < 1e-9
    # st2 row-order reconstruction + per-frame counts
    pairs = P19.build_pairs_new()
    assert len(pairs) == 468
    fi_arr = np.array([p['fi'] for p in pairs])
    for fi in range(3):
        msk = fi_arr == fi
        assert msk.sum() == 156
        e0 = pairs[np.nonzero(msk)[0][0]]
        assert e0['rece'] == P19.frame_sent(fi, e0['ent'], e0['ks'])
        assert e0['don'] == P19.frame_sent(fi, e0['ent'], e0['kd'])
        # within-frame order: ks blocks, kd blocks, entity runs
        sub = [p for p in pairs if p['fi'] == fi]
        assert len({(p['ks'], p['kd'], p['ent']) for p in sub}) == 156
    # st3 frozen anchors: SRC subspace angles + energy fracs vs P4315 report
    for mdl in ('qwen', 'gemma'):
        last = LAYERS_BY_MODEL[mdl] - 1
        Up, Uc = P19.source_subspaces(mdl, last)
        pa = P19.principal_angles(Up, Uc)
        rep15 = json.load(open(os.path.join(
            HERE, 'result', 'p4315_principal_angles',
            f'report_{mdl}.json'), encoding='utf-8'))
        ref = np.array(rep15['principal_angles_deg'])
        assert np.abs(pa - ref).max() < 0.05, (mdl, pa, ref)
        zsrc = np.load(os.path.join(RACE_RES, f'states_{mdl}.npz'))
        Dsrc = zsrc['H_d'].astype(np.float64) - zsrc['H_r'].astype(np.float64)
        ev = np.linalg.svd(Dsrc, compute_uv=False) ** 2
        frac = ev[:3] / ev.sum()
        ref_frac = np.array(rep15['pca_energy_top3_frac'])
        assert np.abs(frac - ref_frac).max() < 5e-5, (mdl, frac, ref_frac)
        H_r, H_d = load_states(mdl)
        D = H_d - H_r
        for fi, sl in frame_slices().items():
            assert np.abs(D[sl]).sum() > 0
    # st4 gates arithmetic + LOO sanity on synthetic separable data
    assert (G_F3SUFF, G_SPEC, G_STMTSHARE, G_RAND, G_DIM, MIN_VALID) == \
        (0.50, 0.15, 0.50, 0.10, 0.05, 200)
    cen = np.array([[0, 0], [5, 0], [0, 5], [5, 5]])
    y = np.repeat(np.arange(4), 8)
    Xs = cen[y] + 0.1 * rng.standard_normal((32, 2))
    assert loo_centroid_acc(Xs, y) > 0.9
    # st5 width rule (inherited trap) + rand determinism
    for mx in range(1, 64):
        assert mx < ((mx + 8) // 8) * 8, mx
    r1 = np.random.default_rng(SEED).standard_normal(8)
    r2 = np.random.default_rng(SEED).standard_normal(8)
    assert np.array_equal(r1, r2)
    log('selftest 5/5 PASS')


def smoke(model):
    import p4314_m2_subspace_race as P14
    nl = LAYERS_BY_MODEL[model]
    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    import p4245_hierarchy_compress as P45
    e1 = P45.HIER['食物']['classes']['水果'][1]
    e2 = P45.HIER['动物']['classes']['哺乳动物'][1]
    sents_r = [P19.frame_sent(2, e1, '水果'), P19.frame_sent(2, e2, '水果')]
    sents_d = [P19.frame_sent(2, e1, '动物'), P19.frame_sent(2, e2, '动物')]
    H_r = P19.capture_last(m, sents_r, nl)
    H_d = P19.capture_last(m, sents_d, nl)
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in CLS_WORDS]
    base = P19.cls_logits_batch(m, H_r, tok_ids)
    U = P19.orthonormal_rows(
        np.random.default_rng(SEED).standard_normal((3, H_r.shape[1])))
    lg = P19.cls_logits_batch(m, P19.patch(H_r, H_d, U).astype(np.float32),
                              tok_ids)
    m.close()
    assert base.shape == (2, 3) and lg.shape == (2, 3)
    assert np.isfinite(base).all() and np.isfinite(lg).all()
    log(f'smoke {model} PASS: base={base.round(3).tolist()} '
        f'f3patched={lg.round(3).tolist()}')


def main(model):
    import p4314_m2_subspace_race as P14
    log(f'--- {model}: P4322 main')
    pairs = P19.build_pairs_new()
    fi_arr = np.array([p['fi'] for p in pairs])
    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
    ks_arr = np.array([ks_idx[p['ks']] for p in pairs])
    kd_arr = np.array([ks_idx[p['kd']] for p in pairs])

    H_r, H_d = load_states(model)
    D = H_d - H_r
    last = LAYERS_BY_MODEL[model] - 1
    U_src, U_conf = P19.source_subspaces(model, last)
    Ufr = per_frame_pcas(D)
    U_p5f3 = np.linalg.svd(D[frame_slices()[2]],
                           full_matrices=False)[2][:5]
    sets = {'SRC': U_src, 'CONF': U_conf, 'F1': Ufr[0], 'F2': Ufr[1],
            'F3': Ufr[2]}

    # ---- Part A geometry (zero GPU) ----
    names = ['SRC', 'F1', 'F2', 'F3']
    zsrc = np.load(os.path.join(RACE_RES, f'states_{model}.npz'))
    D_srcfield = zsrc['H_d'].astype(np.float64) - zsrc['H_r'].astype(
        np.float64)
    row_D = {'SRC': D_srcfield, 'F1': D[frame_slices()[0]],
             'F2': D[frame_slices()[1]], 'F3': D[frame_slices()[2]]}
    ang = {f'{a}_vs_{b}': [round(float(x), 2) for x in
                           P19.principal_angles(sets[a], sets[b])]
           for i, a in enumerate(names) for b in names[i + 1:]}
    energy = {f'{a}_to_{b}': round(proj_energy(row_D[a], sets[b]), 4)
              for a in names for b in names}
    curves = {}
    for fi in range(3):
        ev = np.linalg.svd(D[frame_slices()[fi]], compute_uv=False) ** 2
        curves[FRAME_NAMES[fi]] = {
            'top10_frac': [round(float(x), 4) for x in
                           (ev[:10] / ev.sum())],
            'participation_ratio': round(
                float(ev.sum() ** 2 / (ev ** 2).sum()), 3)}
    geom = dict(model=model, angles_deg=ang, proj_energy=energy,
                energy_curves=curves, shared_axes_lt30={
                    f'{a}_vs_{b}': int(sum(1 for x in
                                           P19.principal_angles(sets[a],
                                                                sets[b])
                                           if x < 30))
                    for i, a in enumerate(names) for b in names[i + 1:]})
    log(f'geometry angles={ang}')
    log(f'geometry energy={energy}')

    # ---- Part B GPU arms ----
    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in CLS_WORDS]
    mg = {}
    mg['base'] = P19.cls_logits_batch(m, H_r.astype(np.float32), tok_ids)
    # bit anchor vs frozen raw npz
    zraw = np.load(os.path.join(P19.RES, f'raw_{model}.npz'))
    dev = float(np.abs(mg['base'] - zraw['mg_base']).max())
    log(f'base anchor max|dev| vs raw mg_base = {dev:.2e}')
    assert dev < 1e-4, 'base bit-anchor failed'
    for an, U in (('f1', Ufr[0]), ('f2', Ufr[1]), ('f3', Ufr[2]),
                  ('f3p5', U_p5f3)):
        Ht = P19.patch(H_r, H_d, U)
        mg[an] = P19.cls_logits_batch(m, Ht.astype(np.float32), tok_ids)
        log(f'arm {an} logits done')
    m.close()

    np.savez_compressed(
        os.path.join(RES, f'raw_{model}.npz'),
        **{f'mg_{k}': v.astype(np.float32) for k, v in mg.items()},
        U_F1=Ufr[0].astype(np.float32), U_F2=Ufr[1].astype(np.float32),
        U_F3=Ufr[2].astype(np.float32),
        U_P5F3=U_p5f3.astype(np.float32))

    valid = np.argmax(mg['base'], axis=1) == ks_arr
    rep19 = json.load(open(os.path.join(P19.RES, f'report_{model}.json'),
                           encoding='utf-8'))
    assert int(valid.sum()) == rep19['n_valid'], \
        (int(valid.sum()), rep19['n_valid'])

    def flip(arm, msk):
        return float((np.argmax(mg[arm], axis=1) == kd_arr)[msk & valid]
                     .mean())

    msk_f3 = fi_arr == 2
    msk_stmt = (fi_arr == 0) | (fi_arr == 1)
    fl = {}
    per_frame = {}
    for an in ('f1', 'f2', 'f3', 'f3p5'):
        per_frame[an] = {FRAME_NAMES[fi]: round(flip(an, fi_arr == fi), 4)
                         for fi in range(3)}
        fl[an] = flip(an, np.ones(len(pairs), bool))
        log(f'arm {an} pooled={fl[an]:.4f} per_frame={per_frame[an]}')
    # existing frozen arms per-frame (offline from raw npz)
    for an in ('pca3_src', 'conf3_src', 'pca3_ins', 'rand3', 'full'):
        m = zraw[f'mg_{an}']
        per_frame[an] = {FRAME_NAMES[fi]: round(
            float((np.argmax(m, axis=1) == kd_arr)
                  [(fi_arr == fi) & valid].mean()), 4) for fi in range(3)}
        log(f'legacy arm {an} per_frame={per_frame[an]}')

    # LOO readout per frame (geometry, zero GPU)
    loo = {}
    for fi in range(3):
        sl = frame_slices()[fi]
        msk = sl.start + np.arange(sl.stop - sl.start)
        vm = valid[msk]
        X3 = D[sl] @ Ufr[fi].T
        loo[FRAME_NAMES[fi]] = {
            'top3_own': round(loo_centroid_acc(X3[vm], kd_arr[msk][vm]), 3),
            'fulldim': round(loo_centroid_acc(D[sl][vm], kd_arr[msk][vm]), 3)}
    log(f'LOO readout per frame={loo}')

    # ---- gates & verdict ----
    g_f3suff = flip('f3', msk_f3) >= G_F3SUFF
    g_spec = flip('f3', msk_f3) - flip('f3', msk_stmt) >= G_SPEC
    g_share = flip('f1', fi_arr == 1) >= G_STMTSHARE
    g_rand = float((np.argmax(zraw['mg_rand3'], axis=1) == kd_arr)
                   [valid].mean()) <= G_RAND
    g_dim = flip('f3p5', msk_f3) - flip('f3', msk_f3) <= G_DIM
    if g_f3suff and g_spec and g_rand:
        v0 = 'CONFIRMED'
    elif g_f3suff and g_rand:
        v0 = 'PARTIAL'
    else:
        v0 = 'REJECTED'
    verdict = f'F3SUBSPACE_{v0}_' + ('STMTSHARE' if g_share else 'STMTSPLIT') \
        + ('_DIM3' if g_dim else '_DIMOPEN')
    if valid.sum() < MIN_VALID:
        verdict += '_LOWPOWER'
    out = dict(model=model, verdict=verdict,
               n_valid=int(valid.sum()),
               base_anchor_maxdev=dev,
               flips_pooled={k: round(v, 4) for k, v in fl.items()},
               per_frame=per_frame, loo_readout=loo,
               gate=dict(g_f3suff=bool(g_f3suff), g_spec=bool(g_spec),
                         g_stmtshare=bool(g_share), g_rand=bool(g_rand),
                         g_dim=bool(g_dim),
                         f3_f3=round(flip('f3', msk_f3), 4),
                         f3_stmt=round(flip('f3', msk_stmt), 4),
                         f1_on_f2=round(flip('f1', fi_arr == 1), 4),
                         f3p5_minus_f3=round(flip('f3p5', msk_f3)
                                             - flip('f3', msk_f3), 4)),
               geometry=geom)
    json.dump(out, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'{model} VERDICT {verdict}')
    return verdict


if __name__ == '__main__':
    PREREG_SHA = hashlib.sha256(open(os.path.join(HERE, 'p4322_PREREG_v1.md'),
                                     'rb').read()).hexdigest()
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    ap.add_argument('--model', choices=['qwen', 'gemma'], default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke(a.model)
    else:
        v = main(a.model)
        print(f'P4322_MAIN_EXIT model={a.model} verdict={v} '
              f'prereg_sha={PREREG_SHA}', flush=True)
    print('SCRIPT_EXIT 0', flush=True)
