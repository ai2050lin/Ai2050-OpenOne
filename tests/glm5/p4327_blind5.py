# -*- coding: utf-8 -*-
"""P4327 - blind prediction 5: mood-layer switch test (qwen/gemma).

PREREG v1 (frozen 2026-12-16 16:08, tests/glm5/p4327_PREREG_v1.md).
Frozen predictions (theory v3.37 AX8):
  ⑤a period frame `{e}算{cls}。`       -> src pathway ALIVE
  ⑤b class-word-mid `算{cls}的是{e}`   -> src pathway ALIVE
  ⑤c mood family `…吗？` / `…吧`      -> src pathway DEAD
  H3 comma frame: exploratory, no frozen prediction.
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

RES = os.path.join(HERE, 'result', 'p4327_blind5')
os.makedirs(RES, exist_ok=True)
LAYERS_BY_MODEL = P19.LAYERS_BY_MODEL
ENGINE_BY_MODEL = P19.ENGINE_BY_MODEL
CLS_WORDS = P19.CLS_WORDS
SEED = 4327
G_ALIVE = 0.50
G_DEAD = 0.20
MIN_VALID = 100
FRAMES = [
    ('H1', lambda e, c: f'{e}算{c}。'),
    ('H2', lambda e, c: f'算{c}的是{e}'),
    ('H3', lambda e, c: f'{e}算{c}，'),
    ('H4', lambda e, c: f'{e}算{c}吗？'),
    ('H5', lambda e, c: f'{e}算{c}吧'),
]
T0 = time.time()


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'console_live.log'), 'a',
              encoding='utf-8') as fh:
        fh.write(line + '\n')


def build_rows():
    ents = P19.new_entities()
    out = []
    for nm, fn in FRAMES:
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
    return out


def selftest():
    rng = np.random.default_rng(19)
    rows = build_rows()
    assert len(rows) == 5
    # st1 gates + prediction table integrity
    assert (G_ALIVE, G_DEAD, MIN_VALID) == (0.50, 0.20, 100)
    assert FRAMES[0][1]('苹果', '水果') == '苹果算水果。'
    assert FRAMES[1][1]('苹果', '水果') == '算水果的是苹果'
    assert FRAMES[4][1]('苹果', '水果') == '苹果算水果吧'
    # st2 frozen anchor: SRC vs F3 angles vs P4322 report
    for mdl in ('qwen', 'gemma'):
        last = LAYERS_BY_MODEL[mdl] - 1
        Up, _ = P19.source_subspaces(mdl, last)
        z19 = np.load(os.path.join(P19.RES, f'states_{mdl}.npz'))
        D19 = z19['H_d'].astype(np.float64) - z19['H_r'].astype(np.float64)
        u_f3 = np.linalg.svd(D19[312:468], full_matrices=False)[2][:3]
        ref = json.load(open(os.path.join(HERE, 'result', 'p4322_f3_subspace',
                                          f'report_{mdl}.json'),
                             encoding='utf-8'))['geometry']['angles_deg'][
            'SRC_vs_F3']
        pa = P19.principal_angles(Up, u_f3)
        assert np.abs(pa - np.array(ref)).max() < 0.05, (mdl, pa, ref)
        assert np.isfinite(z19['H_r']).all()
    # st3 rand determinism + patch identity
    r1 = np.random.default_rng(SEED).standard_normal(8)
    r2 = np.random.default_rng(SEED).standard_normal(8)
    assert np.array_equal(r1, r2)
    X = rng.standard_normal((20, 16))
    _, _, Vt = np.linalg.svd(X, full_matrices=True)
    Hr = rng.standard_normal((20, 16))
    Hd = rng.standard_normal((20, 16))
    assert np.abs(P19.patch(Hr, Hd, Vt) - Hd).max() < 1e-9
    log('selftest 3/3 PASS')


def main(model):
    import p4314_m2_subspace_race as P14
    log(f'--- {model}: P4327 main')
    rows = build_rows()
    nl = LAYERS_BY_MODEL[model]
    last = nl - 1
    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}

    own_fp = os.path.join(RES, f'states_{model}.npz')
    Hr = [None] * 5
    Hd = [None] * 5
    if os.path.exists(own_fp):
        zown = np.load(own_fp)
        for gi, (nm, _fn) in enumerate(FRAMES):
            Hr[gi] = zown[f'Hr_{nm}'].astype(np.float64)
            Hd[gi] = zown[f'Hd_{nm}'].astype(np.float64)
        log(f'states reused from {own_fp}')
    else:
        mod = importlib.import_module(ENGINE_BY_MODEL[model])
        m = mod.Engine()
        for gi, (nm, _fn) in enumerate(FRAMES):
            Hr[gi] = P19.capture_last(
                m, [r['rece'] for r in rows[gi]], nl).astype(np.float64)
            Hd[gi] = P19.capture_last(
                m, [r['don'] for r in rows[gi]], nl).astype(np.float64)
            log(f'captured {nm}')
        m.close()
        np.savez_compressed(own_fp,
                            **{f'Hr_{nm}': Hr[gi].astype(np.float32)
                               for gi, (nm, _f) in enumerate(FRAMES)},
                            **{f'Hd_{nm}': Hd[gi].astype(np.float32)
                               for gi, (nm, _f) in enumerate(FRAMES)})
        log('states saved (pre-analysis)')

    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in CLS_WORDS]
    flat_r = np.concatenate(Hr)
    flat_d = np.concatenate(Hd)
    U_src, _Uc = P19.source_subspaces(model, last)
    U_f3 = np.load(os.path.join(P22.RES, f'raw_{model}.npz'))['U_F3']\
        .astype(np.float64)
    U_rand = P19.orthonormal_rows(
        np.random.default_rng(SEED).standard_normal((3, flat_r.shape[1])))
    base_flat = P19.cls_logits_batch(m, flat_r.astype(np.float32), tok_ids)
    inj = {}
    for an, U in (('src', U_src), ('f3', U_f3), ('rand', U_rand)):
        Ht = P19.patch(flat_r, flat_d, U)
        inj[an] = P19.cls_logits_batch(m, Ht.astype(np.float32), tok_ids)
        log(f'inj arm {an} done')
    ug_self = {}
    for gi, (nm, _fn) in enumerate(FRAMES):
        sl = slice(gi * 156, (gi + 1) * 156)
        U = np.linalg.svd(Hd[gi] - Hr[gi], full_matrices=False)[2][:3]
        Ht = P19.patch(flat_r[sl], flat_d[sl], U)
        ug_self[nm] = P19.cls_logits_batch(m, Ht.astype(np.float32),
                                           tok_ids)
    m.close()

    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        mg_base=base_flat.astype(np.float32),
                        **{f'mg_{an}': inj[an].astype(np.float32)
                           for an in inj},
                        **{f'mg_self_{nm}': v.astype(np.float32)
                           for nm, v in ug_self.items()})

    ks_flat = np.array([ks_idx[r['ks']] for rf in rows for r in rf])
    kd_flat = np.array([ks_idx[r['kd']] for rf in rows for r in rf])
    fi_flat = np.concatenate([np.full(156, gi) for gi in range(5)])
    valid_flat = np.argmax(base_flat, axis=1) == ks_flat

    def fl(arr, msk):
        return float((np.argmax(arr, axis=1) == kd_flat)[msk & valid_flat]
                     .mean())

    table = {}
    for gi, (nm, _fn) in enumerate(FRAMES):
        msk = fi_flat == gi
        nv = int((msk & valid_flat).sum())
        ev = np.linalg.svd(Hd[gi] - Hr[gi], compute_uv=False) ** 2
        row = dict(n_valid=nv,
                   base_own_rate=round(float((msk & valid_flat).mean()), 3),
                   flip_src=round(fl(inj['src'], msk), 4),
                   flip_f3=round(fl(inj['f3'], msk), 4),
                   flip_rand=round(fl(inj['rand'], msk), 4),
                   flip_self=round(
                       float((np.argmax(ug_self[nm], axis=1) == kd_flat[msk])
                             [valid_flat[msk]].mean()), 4),
                   energy_top3=round(float((ev[:3] / ev.sum()).sum()), 4),
                   lowpower=nv < MIN_VALID)
        table[nm] = row
        log(f'{nm}: src={row["flip_src"]} f3={row["flip_f3"]} '
            f'self={row["flip_self"]} nv={nv}')

    g_h1 = table['H1']['flip_src'] >= G_ALIVE
    g_h2 = table['H2']['flip_src'] >= G_ALIVE
    g_h4 = table['H4']['flip_src'] <= G_DEAD
    g_h5 = table['H5']['flip_src'] <= G_DEAD
    if g_h1 and g_h2 and g_h4 and g_h5:
        verdict = 'BLIND5_PASS'
    elif (not g_h1 or not g_h2) and g_h4 and g_h5:
        verdict = 'BLIND5_FAIL'
    else:
        verdict = 'BLIND5_PARTIAL'
    out = dict(model=model, verdict=verdict, table=table,
               gate=dict(g_h1=bool(g_h1), g_h2=bool(g_h2),
                         g_h4=bool(g_h4), g_h5=bool(g_h5)))
    json.dump(out, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'{model} VERDICT {verdict}')
    return verdict


if __name__ == '__main__':
    PREREG_SHA = hashlib.sha256(open(os.path.join(HERE, 'p4327_PREREG_v1.md'),
                                     'rb').read()).hexdigest()
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'main'], required=True)
    ap.add_argument('--model', choices=['qwen', 'gemma'], default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        v = main(a.model)
        print(f'P4327_MAIN_EXIT model={a.model} verdict={v} '
              f'prereg_sha={PREREG_SHA}', flush=True)
    print('SCRIPT_EXIT 0', flush=True)
