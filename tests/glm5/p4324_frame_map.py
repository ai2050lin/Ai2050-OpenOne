# -*- coding: utf-8 -*-
"""P4324 - feature-mapping frame grid scan (qwen/gemma).

PREREG v1 (frozen 2026-12-16 15:44, tests/glm5/p4324_PREREG_v1.md).

Which linguistic feature triggers the statement/interrogative write-path
separation? 7-frame factor grid (Q-marker / particle 呢 / question mark /
class-word position / negation); per-frame subspace extraction +
cross-injection. G0/G5 reuse frozen P4319 states (byte-identical texts).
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

import p4319_m2_xmaterial as P19  # noqa: E402
import p4322_f3_subspace as P22   # noqa: E402

RES = os.path.join(HERE, 'result', 'p4324_frame_map')
os.makedirs(RES, exist_ok=True)
LAYERS_BY_MODEL = P19.LAYERS_BY_MODEL
ENGINE_BY_MODEL = P19.ENGINE_BY_MODEL
CLS_WORDS = P19.CLS_WORDS
SEED = 4324
CHUNK = 48
G_F3HI = 0.50
G_SRCLO = 0.20
G_STMTLO = 0.20
G_SRCHI = 0.50
# gi -> (builder, features dict)
FRAMES = [
    ('G0', lambda e, c: f'{e}算{c}',
     dict(qmark=0, ne=0, qm=0, clsfinal=1, neg=0)),
    ('G1', lambda e, c: f'{e}算{c}呢？',
     dict(qmark=0, ne=1, qm=1, clsfinal=0, neg=0)),
    ('G2', lambda e, c: f'{e}算{c}？',
     dict(qmark=0, ne=0, qm=1, clsfinal=1, neg=0)),
    ('G3', lambda e, c: f'{e}算{c}呢',
     dict(qmark=0, ne=1, qm=0, clsfinal=0, neg=0)),
    ('G4', lambda e, c: f'{e}算不算{c}',
     dict(qmark=1, ne=0, qm=0, clsfinal=1, neg=0)),
    ('G5', lambda e, c: f'{e}算不算{c}呢？',
     dict(qmark=1, ne=1, qm=1, clsfinal=0, neg=0)),
    ('G6', lambda e, c: f'{e}不算{c}？',
     dict(qmark=0, ne=0, qm=1, clsfinal=1, neg=1)),
]
FEATURES = ['qmark', 'ne', 'qm', 'clsfinal', 'neg']
REUSE = {0: 0, 5: 2}   # frame index -> P4319 fi slice
T0 = time.time()


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'console_live.log'), 'a',
              encoding='utf-8') as fh:
        fh.write(line + '\n')


def build_rows():
    """rows[gi] = list of 156 dicts (ks, kd, ent, rece, don), P4319 order."""
    ents = P19.new_entities()
    out = []
    for gi, (nm, fn, _f) in enumerate(FRAMES):
        rows = []
        for ks in CLS_WORDS:
            for kd in CLS_WORDS:
                if kd == ks:
                    continue
                for d, c, e in ents:
                    rows.append(dict(ks=ks, kd=kd, ent=e,
                                     rece=fn(e, ks), don=fn(e, kd)))
        assert len(rows) == 156
        out.append(rows)
    # G0/G5 byte-identity vs P4319 builders
    p19_pairs = P19.build_pairs_new()
    for gi, fi in ((0, 0), (5, 2)):
        sub = [p for p in p19_pairs if p['fi'] == fi]
        for a, b in zip(out[gi], sub):
            assert a['rece'] == b['rece'] and a['don'] == b['don'], \
                (gi, a['rece'], b['rece'])
    return out


def frame_pca(D_blk):
    return np.linalg.svd(D_blk, full_matrices=False)[2][:3]


def patch_rows(Hr, Hd, U):
    P = U.T @ U
    return Hr + (Hd - Hr) @ P.T


def selftest():
    rng = np.random.default_rng(17)
    # st1 rows build + byte-identity reuse + feature table
    rows = build_rows()
    assert len(rows) == 7 and all(len(r) == 156 for r in rows)
    # feature prediction of P4319 mapping: F1 stmt-like, F3 interrogative
    ft = {nm: f for nm, _fn, f in FRAMES}
    assert ft['G0']['qmark'] == 0 and ft['G5']['qmark'] == 1
    # st2 patch identity with full basis
    X = rng.standard_normal((30, 24))
    _, _, Vt = np.linalg.svd(X, full_matrices=True)
    Hr = rng.standard_normal((30, 24))
    Hd = rng.standard_normal((30, 24))
    assert np.abs(patch_rows(Hr, Hd, Vt) - Hd).max() < 1e-9
    # st3 frozen anchors (SRC angles vs P4315 report; U_F3 vs P4319 states)
    for mdl in ('qwen', 'gemma'):
        last = LAYERS_BY_MODEL[mdl] - 1
        Up, _Uc = P19.source_subspaces(mdl, last)
        rep15 = json.load(open(os.path.join(
            HERE, 'result', 'p4315_principal_angles',
            f'report_{mdl}.json'), encoding='utf-8'))
        z19 = np.load(os.path.join(P19.RES, f'states_{mdl}.npz'))
        D19 = z19['H_d'].astype(np.float64) - z19['H_r'].astype(np.float64)
        u_f3_chk = np.linalg.svd(D19[312:468], full_matrices=False)[2][:3]
        pa = P19.principal_angles(Up, u_f3_chk)
        ref = json.load(open(os.path.join(
            HERE, 'result', 'p4322_f3_subspace', f'report_{mdl}.json'),
            encoding='utf-8'))['geometry']['angles_deg']['SRC_vs_F3']
        assert np.abs(pa - np.array(ref)).max() < 0.05, (mdl, pa, ref)
        # states slices for reuse frames exist and are finite
        z = np.load(os.path.join(P19.RES, f'states_{mdl}.npz'))
        for fi in (0, 2):
            sl = slice(fi * 156, (fi + 1) * 156)
            assert np.isfinite(z['H_r'][sl]).all()
    # st4 gates + rand determinism
    assert (G_F3HI, G_SRCLO, G_STMTLO, G_SRCHI) == (0.50, 0.20, 0.20, 0.50)
    r1 = np.random.default_rng(SEED).standard_normal(8)
    r2 = np.random.default_rng(SEED).standard_normal(8)
    assert np.array_equal(r1, r2)
    log('selftest 4/4 PASS')


def smoke(model):
    import p4314_m2_subspace_race as P14
    nl = LAYERS_BY_MODEL[model]
    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    import p4245_hierarchy_compress as P45
    e1 = P45.HIER['食物']['classes']['水果'][1]
    e2 = P45.HIER['动物']['classes']['哺乳动物'][1]
    fn = FRAMES[1][1]
    H_r = P19.capture_last(m, [fn(e1, '水果'), fn(e2, '水果')], nl)
    H_d = P19.capture_last(m, [fn(e1, '动物'), fn(e2, '动物')], nl)
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in CLS_WORDS]
    base = P19.cls_logits_batch(m, H_r, tok_ids)
    U = frame_pca(H_d.astype(np.float64) - H_r.astype(np.float64))
    lg = P19.cls_logits_batch(m, patch_rows(H_r.astype(np.float64),
                                            H_d.astype(np.float64),
                                            U).astype(np.float32), tok_ids)
    m.close()
    assert base.shape == (2, 3) and np.isfinite(base).all()
    assert np.isfinite(lg).all()
    log(f'smoke {model} PASS: base={base.round(3).tolist()}')


def main(model):
    import p4314_m2_subspace_race as P14
    log(f'--- {model}: P4324 main')
    rows = build_rows()
    nl = LAYERS_BY_MODEL[model]
    last = nl - 1
    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}

    # ---- states: reuse own saved npz if present, else P4319 + capture ----
    own_fp = os.path.join(RES, f'states_{model}.npz')
    Hr = [None] * 7
    Hd = [None] * 7
    if os.path.exists(own_fp):
        zown = np.load(own_fp)
        for gi, (nm, _fn, _f) in enumerate(FRAMES):
            Hr[gi] = zown[f'Hr_{nm}'].astype(np.float64)
            Hd[gi] = zown[f'Hd_{nm}'].astype(np.float64)
        log(f'states reused from {own_fp}')
    z19 = np.load(os.path.join(P19.RES, f'states_{model}.npz'))
    for gi, fi in REUSE.items():
        sl = slice(fi * 156, (fi + 1) * 156)
        Hr[gi] = z19['H_r'][sl].astype(np.float64)
        Hd[gi] = z19['H_d'][sl].astype(np.float64)
    need = [gi for gi in range(7) if Hr[gi] is None]
    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    for gi in need:
        nm = FRAMES[gi][0]
        Hr[gi] = P19.capture_last(
            m, [r['rece'] for r in rows[gi]], nl).astype(np.float64)
        Hd[gi] = P19.capture_last(
            m, [r['don'] for r in rows[gi]], nl).astype(np.float64)
        log(f'captured {nm}')
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in CLS_WORDS]
    base = [P19.cls_logits_batch(m, Hr[gi].astype(np.float32), tok_ids)
            for gi in range(7)]
    m.close()
    np.savez_compressed(os.path.join(RES, f'states_{model}.npz'),
                        **{f'Hr_{FRAMES[gi][0]}': Hr[gi].astype(np.float32)
                           for gi in range(7)},
                        **{f'Hd_{FRAMES[gi][0]}': Hd[gi].astype(np.float32)
                           for gi in range(7)})
    log('states saved (pre-analysis)')

    # ---- frozen subspaces ----
    U_src, _Uc = P19.source_subspaces(model, last)
    U_f3 = np.load(os.path.join(P22.RES, f'raw_{model}.npz'))['U_F3']\
        .astype(np.float64)
    U_f1 = np.load(os.path.join(P22.RES, f'raw_{model}.npz'))['U_F1']\
        .astype(np.float64)
    U_rand = P19.orthonormal_rows(
        np.random.default_rng(SEED).standard_normal((3, Hr[0].shape[1])))
    UG = [frame_pca(Hd[gi] - Hr[gi]) for gi in range(7)]

    # ---- injections (logits only) ----
    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    flat_r = np.concatenate([Hr[gi] for gi in range(7)])
    flat_d = np.concatenate([Hd[gi] for gi in range(7)])
    n7 = 7 * 156
    ks_flat = np.array([ks_idx[r['ks']] for rows_f in rows for r in rows_f])
    kd_flat = np.array([ks_idx[r['kd']] for rows_f in rows for r in rows_f])
    base_flat = np.concatenate(base)
    valid_flat = np.argmax(base_flat, axis=1) == ks_flat

    def logits_of(H):
        return P19.cls_logits_batch(m, H.astype(np.float32), tok_ids)

    inj = {}
    for an, U in (('f3', U_f3), ('src', U_src), ('rand', U_rand)):
        inj[an] = logits_of(patch_rows(flat_r, flat_d, U))
        log(f'inj arm {an} over all 7 frames done')
    ug_flat = {}
    for gi in range(7):
        ug_flat[gi] = logits_of(patch_rows(flat_r, flat_d, UG[gi]))
    m.close()
    log('per-frame own-subspace arms done')

    def fl(arr, msk):
        return float((np.argmax(arr, axis=1) == kd_flat)[msk & valid_flat]
                     .mean())

    fi_flat = np.concatenate([np.full(156, gi) for gi in range(7)])
    table = {}
    for gi in range(7):
        nm = FRAMES[gi][0]
        msk = fi_flat == gi
        msk_f1 = fi_flat == 0
        msk_f3 = fi_flat == 5
        own = fl(ug_flat[gi], msk)
        row = dict(
            n_valid=int((msk & valid_flat).sum()),
            base_own_rate=round(float((msk & valid_flat).mean()), 3),
            flip_uf3_to_G=round(fl(inj['f3'], msk), 4),
            flip_usrc_to_G=round(fl(inj['src'], msk), 4),
            flip_urand_to_G=round(fl(inj['rand'], msk), 4),
            flip_uG_self=round(own, 4),
            flip_uG_to_F1=round(fl(ug_flat[gi], msk_f1), 4),
            flip_uG_to_F3=round(fl(ug_flat[gi], msk_f3), 4),
            angles_to_F3=[round(float(x), 2) for x in
                          P19.principal_angles(UG[gi], U_f3)],
            angles_to_SRC=[round(float(x), 2) for x in
                           P19.principal_angles(UG[gi], U_src)],
            angles_to_F1=[round(float(x), 2) for x in
                          P19.principal_angles(UG[gi], U_f1)])
        ev = np.linalg.svd(Hd[gi] - Hr[gi], compute_uv=False) ** 2
        row['energy_top3'] = round(float((ev[:3] / ev.sum()).sum()), 4)
        X3 = (Hd[gi] - Hr[gi]) @ UG[gi].T
        vm = valid_flat[msk]
        loo = P22.loo_centroid_acc(X3[vm], kd_flat[msk][vm]) \
            if vm.sum() > 10 else None
        row['loo_top3_own'] = round(float(loo), 3) if loo else None
        if row['flip_uf3_to_G'] >= G_F3HI and \
                row['flip_usrc_to_G'] <= G_SRCLO:
            row['cluster'] = 'F3-like'
        elif row['flip_usrc_to_G'] >= G_SRCHI and \
                row['flip_uf3_to_G'] <= G_STMTLO:
            row['cluster'] = 'stmt-like'
        else:
            row['cluster'] = 'mixed'
        table[nm] = row
        log(f'{nm}: cluster={row["cluster"]} uf3={row["flip_uf3_to_G"]} '
            f'src={row["flip_usrc_to_G"]} self={row["flip_uG_self"]}')

    # ---- feature attribution ----
    clusters = {nm: table[nm]['cluster'] for nm, _f, _x in FRAMES}
    f3set = {nm for nm, c in clusters.items() if c == 'F3-like'}
    stmtset = {nm for nm, c in clusters.items() if c == 'stmt-like'}
    explained = None
    for feat in FEATURES:
        f1_frames = {nm for nm, _f, x in FRAMES if x[feat] == 1}
        f0_frames = {nm for nm, _f, x in FRAMES if x[feat] == 0}
        if f1_frames and f0_frames and f1_frames == f3set and \
                f0_frames == stmtset:
            explained = feat
            break
    unmixed = all(c != 'mixed' for c in clusters.values())
    if explained and unmixed:
        verdict = f'MAPPING_EXPLAINED_{explained.upper()}'
    elif explained and not unmixed:
        verdict = f'MAPPING_EXPLAINED_{explained.upper()}_WITHMIXED'
    elif unmixed:
        verdict = 'MAPPING_PARTIAL_NOSINGLEFEATURE'
    else:
        verdict = 'MAPPING_MIXED'
    out = dict(model=model, verdict=verdict, clusters=clusters,
               feature_table={nm: f for nm, _f, f in FRAMES},
               explained_feature=explained, table=table)
    json.dump(out, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'{model} VERDICT {verdict} clusters={clusters}')
    return verdict


if __name__ == '__main__':
    PREREG_SHA = hashlib.sha256(open(os.path.join(HERE, 'p4324_PREREG_v1.md'),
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
        print(f'P4324_MAIN_EXIT model={a.model} verdict={v} '
              f'prereg_sha={PREREG_SHA}', flush=True)
    print('SCRIPT_EXIT 0', flush=True)
