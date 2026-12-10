# -*- coding: utf-8 -*-
"""P5n (Phase 3875): answer ordinal-position axis -- paired ask-first vs
ask-second subspace (E1) and rescue patch (E2).

Sequence-structure candidate after P5j JOINT-ABSENT: is the carrying window
organised by the ordinal position of the asked object (1st vs 2nd mentioned)?

Paired design: F rows (ask n1, = P5k material) and S rows (ask n2, = P5h
material) share one rng stream (seed 38681); the paired difference H_F - H_S
cancels noun identity. E1: permutation z of the paired-difference norm.
E2: rescue patch on S rows -- COL (colour only, P5h anchor) vs JOINT
(colour + position residual axis) vs POS (position axis alone).

Prereg: COLOUR_P5N_GLM9_POSAXIS_PREREG_v1.md (v1.1 amended pre-launch after
the 3877 machinery audit: the COL-rescue premise is void because colour-only
carrying is known to be full on this material; COL/JOINT arms kept as
descriptive replication anchors).
Verdicts: AXIS-READABLE / AXIS-ABSENT / POSITION-AXIS-CAUSAL / MATERIAL-WEAK.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import arith_p5f_glm9_bandmap as P5F  # noqa: E402  (forward_src_last)
import arith_p5h_glm9_twoobj as P5H  # noqa: E402  (gen_twoobj, floor)
import arith_p5k_glm9_bindctrl as P5K  # noqa: E402  (gen_twoobj_n1)
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p5c_glm9_attn_face import COLORS  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, delta_flip, flip_rate,
    run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5n_glm9_posaxis'
SEED = 38681                    # shared stream -> F = P5k material, S = P5h
N = 200
N_PERM = 1000
WINDOWS = (20, 24, 28, 32, 36, 38)
SMOKE_WINDOWS = (24, 38)
FLOOR_GATE = 0.8
ONSET_FLIP = 0.5
WEAK_MIN = 0.1
Z_GATE = 5.0
N_BLOCKS = 40

E1_KEYS = ('z', 'T_obs', 'null_mean', 'null_sd', 'cos_col', 'cohens_d')


def capture_both(model, rows_f, rows_s, windows):
    """Last-position Hw for F and S rows + base logits of S rows.
    Capture convention (P3m protocol): state AFTER block b, i.e.
    forward_blocks(b, b+1) per block. NOTE: forward_blocks(b, b) is a NO-OP
    (range(b, b) is empty) and silently captures embeddings -- the bug that
    invalidated P5f/g/h/j E2 scans (audit 3877)."""
    Hf = {w: [] for w in windows}
    Hs = {w: [] for w in windows}
    LG = []
    with model.t.no_grad():
        for st in range(0, len(rows_f), BATCH):
            pf = [r['prompt'] for r in rows_f[st:st + BATCH]]
            ps = [r['prompt'] for r in rows_s[st:st + BATCH]]
            xf, af, mf = prepare(model, pf)
            for b in range(N_BLOCKS):
                xf = forward_blocks(model, xf, af, mf, b, b + 1)
                if b in windows:
                    Hf[b].append(xf[:, -1].float().cpu().numpy())
            xs, as_, ms = prepare(model, ps)
            for b in range(N_BLOCKS):
                xs = forward_blocks(model, xs, as_, ms, b, b + 1)
                if b in windows:
                    Hs[b].append(xs[:, -1].float().cpu().numpy())
            lg = model.model.lm_head(model.decoder.norm(xs))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'capture packet {st // BATCH + 1}/'
                  f'{(len(rows_f) + BATCH - 1) // BATCH}', flush=True)
    Hf = {w: np.concatenate(v, 0) for w, v in Hf.items()}
    Hs = {w: np.concatenate(v, 0) for w, v in Hs.items()}
    return Hf, Hs, np.concatenate(LG, 0)


def e1_axis(Hf_w, Hs_w, n_perm=N_PERM, seed=38751):
    """Paired position axis: d = mean(H_F - H_S); permutation z via random
    sign flips within pairs; cos with colour subspace; Cohen's d of projections."""
    D = Hf_w - Hs_w                       # (n, d)
    d = D.mean(axis=0)
    T_obs = float(np.linalg.norm(d))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, D.shape[0]))
    Tn = np.linalg.norm((signs @ D) / D.shape[0], axis=1)
    mu, sd = float(Tn.mean()), float(Tn.std() + 1e-12)
    z = (T_obs - mu) / sd
    return dict(z=round(float(z), 4), T_obs=round(T_obs, 6),
                null_mean=round(mu, 6), null_sd=round(sd, 6))


def e1_extra(Hf_w, Hs_w, ci_s, classes):
    """cos(d, colour subspace) + Cohen's d of projections (descriptive)."""
    V = colour_space(Hs_w, ci_s, classes=classes)
    d = (Hf_w - Hs_w).mean(axis=0)
    dn = d / (np.linalg.norm(d) + 1e-12)
    cos_col = float(np.linalg.norm(V.T @ dn))
    pf = Hf_w @ dn
    ps = Hs_w @ dn
    sd_pool = np.sqrt((pf.var() + ps.var()) / 2 + 1e-12)
    cd = float((pf.mean() - ps.mean()) / sd_pool)
    return round(cos_col, 4), round(cd, 4)


def qr_joint(V_col, d_resid):
    """Orthonormal joint basis [V_col | d_resid]; asserts no rank loss."""
    M = np.concatenate([V_col, d_resid[:, None]], axis=1)
    Q, R = np.linalg.qr(M)
    diag = np.abs(np.diag(R))
    assert diag.min() > 1e-6, f'rank loss in joint basis: {diag}'
    return Q.copy()


def run_arm(model, p_orig, Hw_w, Hout_src, pairs, w, V, tok_tab, LG_base):
    d_all = [Hout_src[pd['si']] - Hw_w[pd['i']] for pd in pairs]
    cap = float(np.mean([np.linalg.norm(V @ (V.T @ dd)) /
                         max(np.linalg.norm(dd), 1e-12) for dd in d_all]))
    D = [V @ (V.T @ dd) for dd in d_all]
    LG = run_patch_at(model, p_orig, Hw_w, D, 1.0, pairs, w)
    dfs, fls = [], []
    for row, pd in enumerate(pairs):
        lg = LG[row, tok_tab]
        dfs.append(delta_flip(lg, LG_base[pd['i']],
                              COLORS.index(pd['ci']), COLORS.index(pd['cj'])))
        fls.append(flip_rate(lg, COLORS.index(pd['ci']),
                             COLORS.index(pd['cj'])))
    return dict(flip=round(float(np.mean(fls)), 6),
                med=round(float(np.median(dfs)), 6), cap=round(cap, 4))


def verdict_from(floor_min, max_pos, zmax):
    """v1.1 (post-3877): COL baseline is known to carry fully (P5q flip 1.0
    at L36), so the rescue premise is void; JOINT/COL arms are descriptive.
    Frozen v1.1 tree: causal POS test + E1 readability."""
    if floor_min < FLOOR_GATE:
        return 'MATERIAL-WEAK'
    if max_pos >= ONSET_FLIP:
        return 'POSITION-AXIS-CAUSAL'
    if zmax >= Z_GATE:
        return 'AXIS-READABLE'
    return 'AXIS-ABSENT'


def report(vname, floor, e1, arms, smoke):
    msgs = {
        'AXIS-READABLE':
            ('AXIS-READABLE（E1）：配对位置轴可读（z≥5）而位置残差轴 patch 不'
             '因果翻转答案——序列结构在末位读出行有内部签名但非答案承载变量'
             '（3877 后承载基线为颜色构型满承载）。'),
        'AXIS-ABSENT':
            ('AXIS-ABSENT（E1）：配对位置轴不可读（z<5）或位置残差轴整体退化'
             '（r_norm<0.1，配对差完全落在颜色构型子空间内）——序列结构候选'
             '受挫，组织方式候选继续搜索。'),
        'POSITION-AXIS-CAUSAL':
            ('POSITION-AXIS-CAUSAL（E2）：位置残差轴单独 patch 即翻转颜色答案'
             '——位置轴是承载变量之一，重要异常，如实报告。'),
        'MATERIAL-WEAK': ('MATERIAL-WEAK（E1）：地板低，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3875, prereg='COLOUR_P5N_GLM9_POSAXIS_PREREG_v1.md',
                prereg_note='v1.1 amended pre-launch (3877 premise change)',
                floor=floor, e1=e1, arms=arms)


def selftest():
    # 1) pairing: F row i and S row i share the same context sentences
    rf_o, rf_s, rf_p = P5K.gen_twoobj_n1(40, seed=SEED)
    rs_o, rs_s, rs_p = P5H.gen_twoobj(40, seed=SEED)
    for i in range(40):
        ctx_f = rf_o[i]['prompt'].split('Question:')[0]
        ctx_s = rs_o[i]['prompt'].split('Question:')[0]
        assert ctx_f == ctx_s
        q1 = rf_o[i]['prompt'].split('What color is the ')[1].split('?')[0]
        q2 = rs_o[i]['prompt'].split('What color is the ')[1].split('?')[0]
        assert q1 != q2
        assert rf_o[i]['ci'] != rs_o[i]['ci']
    print('SELFTEST-1 pairing ok', flush=True)
    # 2) F rows bit-equal P5k default-seed? no -- same stream, check against
    #    direct regeneration determinism
    rf2, _, _ = P5K.gen_twoobj_n1(40, seed=SEED)
    assert [r['prompt'] for r in rf2] == [r['prompt'] for r in rf_o]
    print('SELFTEST-2 determinism ok', flush=True)
    # 3) permutation statistic: zero mean under true null (synthetic)
    rng = np.random.default_rng(0)
    Hs = rng.standard_normal((60, 32))
    Hf = Hs + rng.standard_normal((60, 32)) * 0.01   # no paired signal
    e = e1_axis(Hf, Hs, n_perm=300, seed=1)
    assert abs(e['z']) < 4.0, e
    Hf2 = Hs + 0.5                                    # strong paired signal
    e2 = e1_axis(Hf2, Hs, n_perm=300, seed=1)
    assert e2['z'] > 8, e2
    print('SELFTEST-3 permutation z ok', flush=True)
    # 4) qr_joint no rank loss / detects collision
    Vc = np.eye(32)[:, :5]
    dres = rng.standard_normal(32)
    dres = dres - Vc @ (Vc.T @ dres)
    dres /= np.linalg.norm(dres)
    Q = qr_joint(Vc, dres)
    assert Q.shape == (32, 6)
    assert np.allclose(Q.T @ Q, np.eye(6), atol=1e-8)
    try:
        qr_joint(Vc, Vc[:, 0])                        # collinear -> must raise
        raise AssertionError('rank collision not detected')
    except AssertionError as ex:
        assert 'rank loss' in str(ex)
    print('SELFTEST-4 qr_joint ok', flush=True)
    # 5) verdict tree (v1.1)
    assert verdict_from(1.0, 0.0, 8.0) == 'AXIS-READABLE'
    assert verdict_from(1.0, 0.0, 1.0) == 'AXIS-ABSENT'
    assert verdict_from(1.0, 0.6, 8.0) == 'POSITION-AXIS-CAUSAL'
    assert verdict_from(0.5, 0.6, 8.0) == 'MATERIAL-WEAK'
    assert isinstance(report('AXIS-ABSENT', {}, {}, {}, True), dict)
    print('SELFTEST-5 verdict tree ok', flush=True)
    print('P5N-SELFTEST-OK', flush=True)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    n = 24 if smoke else N
    seed = SEED + 77 if smoke else SEED
    model = Engine()
    try:
        tok = model.tok
        rf_o, rf_s, rf_p = P5K.gen_twoobj_n1(n, seed=seed)
        rs_o, rs_s, rs_p = P5H.gen_twoobj(n, seed=seed)
        print('== floors ==', flush=True)
        f_f = P5H.colour_floor(model, rf_o, tok)
        f_s = P5H.colour_floor(model, rs_o, tok)
        print(f'floor F={f_f} S={f_s}', flush=True)
        print('== capture F/S ==', flush=True)
        Hf, Hs, LG_s = capture_both(model, rf_o, rs_o, windows)
        cids = np.array([tok.encode(' ' + c, add_special_tokens=False)[0]
                         for c in COLORS])
        ci_s = [COLORS.index(r['ci']) for r in rs_o]
        ci_f = [COLORS.index(r['ci']) for r in rf_o]
        classes_s = sorted(set(ci_s))

        print('== capture sanity (3877 bug regression) ==', flush=True)
        for w in windows:
            sd = float(np.std(Hs[w], axis=0).max())
            nm = float(np.linalg.norm(Hs[w], axis=1).mean())
            assert sd > 0, f'Hw rows identical at L{w} -> embedding capture bug'
            assert nm > 5.0, f'Hw norm {nm} too small at L{w}'
            print(f'-- L{w}: ||H|| mean {nm:.2f} row-std max {sd:.4f}',
                  flush=True)

        print('== E1 paired position axis ==', flush=True)
        e1 = {}
        basis = {}
        for w in windows:
            V_col = colour_space(Hs[w], ci_s, classes=classes_s)
            d = (Hf[w] - Hs[w]).mean(axis=0)
            nd = float(np.linalg.norm(d))
            d_resid = d - V_col @ (V_col.T @ d)
            nr = float(np.linalg.norm(d_resid))
            r_norm = nr / (nd + 1e-12)
            e = e1_axis(Hf[w], Hs[w])
            cos_col, cd = e1_extra(Hf[w], Hs[w], ci_s, classes_s)
            e['cos_col'], e['cohens_d'] = cos_col, cd
            e['norm_d'], e['r_norm'] = round(nd, 6), round(r_norm, 4)
            e1[w] = e
            degenerate = r_norm < 0.1
            if degenerate:
                basis[w] = None
                print(f'-- L{w}: z={e["z"]:.1f} cos_col={cos_col:.3f} '
                      f'd\'={cd:.3f} r_norm={r_norm:.3f} DEGENERATE', flush=True)
            else:
                d_resid_unit = d_resid / (nr + 1e-12)
                basis[w] = (V_col, qr_joint(V_col, d_resid_unit),
                            d_resid_unit[:, None])
                print(f'-- L{w}: z={e["z"]:.1f} cos_col={cos_col:.3f} '
                      f'd\'={cd:.3f} r_norm={r_norm:.3f}', flush=True)
        zmax = max(e['z'] for e in e1.values())
        degenerate_all = all(basis[w] is None for w in windows)

        arms = {}
        p_s = [r['prompt'] for r in rs_o]
        for w in windows:
            Hout_src_s = P5F.forward_src_last(
                model, [r['prompt'] for r in rs_s], w)
            V_col = colour_space(Hs[w], ci_s, classes=classes_s)
            if basis[w] is None:
                arms[w] = dict(COL=run_arm(model, p_s, Hs[w], Hout_src_s,
                                           rs_p, w, V_col, cids, LG_s),
                               JOINT=None, POS=None, degenerate=True)
                print(f'-- L{w} COL flip {arms[w]["COL"]["flip"]:.3f} | '
                      f'JOINT/POS skipped (degenerate)', flush=True)
                continue
            V_joint, V_pos = basis[w][1], basis[w][2]
            arms[w] = {
                'COL': run_arm(model, p_s, Hs[w], Hout_src_s, rs_p, w,
                               V_col, cids, LG_s),
                'JOINT': run_arm(model, p_s, Hs[w], Hout_src_s, rs_p, w,
                                 V_joint, cids, LG_s),
                'POS': run_arm(model, p_s, Hs[w], Hout_src_s, rs_p, w,
                               V_pos, cids, LG_s),
            }
            print(f'-- L{w} COL flip {arms[w]["COL"]["flip"]:.3f} | '
                  f'JOINT flip {arms[w]["JOINT"]["flip"]:.3f} | '
                  f'POS flip {arms[w]["POS"]["flip"]:.3f}', flush=True)
        mc = max(a['COL']['flip'] for a in arms.values())
        mjs = [a['JOINT']['flip'] for a in arms.values() if a['JOINT']]
        mps = [a['POS']['flip'] for a in arms.values() if a['POS']]
        mj = max(mjs) if mjs else 0.0
        mp = max(mps) if mps else 0.0
        vname = verdict_from(min(f_f, f_s), mp, zmax)
        body = report(vname, dict(F=f_f, S=f_s),
                      {str(k): v for k, v in e1.items()},
                      {str(k): v for k, v in arms.items()}, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname} (zmax={zmax:.1f} maxCOL={mc:.3f} '
              f'maxJOINT={mj:.3f} maxPOS={mp:.3f})', flush=True)
        return body
    finally:
        model.close()
        gc.collect()


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
