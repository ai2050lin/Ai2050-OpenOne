# -*- coding: utf-8 -*-
"""P4251: T4 GLM cross-layer amplitude-law profile (P4080 dose-confound
fix). Stage A (zero GPU): GLM conditional-norm gap profile from frozen
p4024 archive (P4073/P4077 caliber). Stage B (GPU): P53 frozen cloze
pipeline, perp@0.4 / scale@0.6329 (FIXED dose) / scale@c_L (descriptive)
at 9 layers; spearman(dm_scale, |gap_z|) law test + scale-perp covariance.
Anchors: A0=3.3641598886913724, perp@0.4@L34 dm=+0.3304 (P4057/P4071).
Prereg: tests/glm5/result/p4251_t4_glm_law/PREREG_v1.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT / 'tests' / 'gpt5'), str(ROOT / 'tests' / 'glm5')]
import p4053_causaxis as P53                                      # noqa: E402
import p4077_gemmascale as P77                                    # noqa: E402

RES = ROOT / 'tests' / 'glm5' / 'result' / 'p4251_t4_glm_law'
RES.mkdir(parents=True, exist_ok=True)
ST24 = ROOT / 'tests' / 'glm5' / 'result' / 'p4024_eqsuf'
SEED = 42510
N_PERM = 2000
LAYERS = [20, 24, 26, 28, 30, 32, 34, 36, 38]
LAYERS_EXT = [16, 18, 20, 22, 24, 26, 28, 30, 32, 33, 34, 35, 36, 37,
              38, 39]
DOSE_PERP = 0.4
C_FIXED = 0.6329
A0_ANCHOR = 3.3641598886913724
PERP04_ANCHOR = 0.3304
G_LAW = 0.6
G_COVAR = 0.6
NOEFF_THR = 0.05
NOEFF_N = 7

T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


def gap_profile_glm(layers=LAYERS):
    """Stage A: per-layer gap/z from p4024 archive (P4077 caliber)."""
    m = json.loads((ST24 / 'materials.json').read_text(encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    st = np.load(ST24 / 'states_all_layers.npy', mmap_mode='r')
    is_isa = np.array(['ISA' in k for k in keys])
    assert is_isa.sum() == len(keys) // 2
    norms = np.empty((st.shape[0], len(keys)), dtype=np.float64)
    for L in range(st.shape[0]):
        norms[L] = np.linalg.norm(np.asarray(st[L], dtype=np.float64),
                                  axis=1)
    rng = np.random.default_rng(SEED)
    gaps, zs = {}, {}
    for L in layers:
        a, b = norms[L][is_isa], norms[L][~is_isa]
        gap = float(np.median(a) - np.median(b))
        pooled = np.concatenate([a, b])
        na = len(a)
        gs = np.empty(N_PERM)
        for k in range(N_PERM):
            pm = rng.permutation(len(pooled))
            gs[k] = np.median(pooled[pm[:na]]) - np.median(pooled[pm[na:]])
        sd = gs.std()
        zs[L] = (gap - gs.mean()) / sd if sd > 1e-12 else 0.0
        gaps[L] = gap
    return gaps, zs


def tail_from(model, xb, pos, mask, width, stop):
    """run_blocks_tail with parameterized start layer (P53 hardcodes 34)."""
    nn = xb.shape[0]
    ang = model.rope(xb, pos)
    for b in range(stop, P53.N_LAYERS):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            xb = pp + layer.mlp.down_proj(hh)
    return xb


def spearman_perm(x, y, n_perm=N_PERM, seed=SEED + 1):
    from scipy.stats import spearmanr
    rho, _ = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    n = len(x)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        r2, _2 = spearmanr(x, y[p])
        if abs(r2) >= abs(rho):
            cnt += 1
    return float(rho), float((cnt + 1) / (n_perm + 1))


def make_arm(model, cloze, es, e2g, cand, ut):
    """Injection-arm closure (P4071 run_arm verbatim, arbitrary layer)."""
    import torch

    def arm(mode, dose, stop_layer):
        out, rho_all = [], []
        for st, ids, vb, pos, mask, width in P53._batches(model, cloze):
            r = width - 1 - 1
            assert bool(vb[:, r].all())
            xb = P53.forward_blocks(model, ids, pos, mask, width,
                                    stop_layer)
            if mode != 'none' and dose > 0:
                h = xb[range(ids.shape[0]), r].float()
                nb = h.norm(dim=1)
                uc = h @ ut
                if mode == 'perp':
                    h2 = h - dose * (h - uc[:, None] * ut[None, :])
                elif mode == 'scale':
                    h2 = dose * h
                else:
                    raise ValueError(mode)
                na = h2.norm(dim=1)
                rho_all.append((na / nb).detach().cpu().numpy())
                xb[range(ids.shape[0]), r] = h2.to(xb.dtype)
            xb = tail_from(model, xb, pos, mask, width, stop_layer)
            lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
            assert np.isfinite(lg).all()
            out.append(lg)
        lg = np.concatenate(out, 0)
        mb = np.asarray(P53.cloze_margins(lg, es, e2g, cand),
                        dtype=np.float64)
        rho = np.concatenate(rho_all) if rho_all else None
        return mb, rho

    return arm


def main(smoke=False):
    import torch
    from kv_bf_glm9 import Engine
    m20 = json.loads((P53.SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)[:6] if smoke else sorted(e2g)
    cloze = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    layers = [34] if smoke else LAYERS

    # Stage A
    gaps, gzs = gap_profile_glm()
    log(f'Stage A gap z: ' + ' '.join(f'L{L}={gzs[L]:+.1f}'
                                      for L in layers))
    cap = dict(stageA=dict(gaps={str(L): gaps[L] for L in LAYERS},
                           gap_z={str(L): gzs[L] for L in LAYERS}))
    with open(RES / 'capture.json', 'w', encoding='utf-8') as fh:
        json.dump(cap, fh, ensure_ascii=False, indent=1, default=float)

    # Stage B
    model = Engine()
    try:
        u, _ = P53.load_axis()
        cand = [model.tok.encode(g, add_special_tokens=False)[0]
                for g in P53.PARENTS]
        ut = torch.from_numpy(np.ascontiguousarray(
            np.asarray(u, dtype=np.float32))).to('cuda')

        arm = make_arm(model, cloze, es, e2g, cand, ut)

        # baseline
        mb0, _ = arm('none', 0.0, 0)
        a0 = float(np.mean(mb0))
        log(f'A0={a0:.4f}')
        if not smoke:
            assert abs(a0 - A0_ANCHOR) < 0.02, f'G-A1 A0 {a0}'

        rows = {}
        for L in layers:
            # perp@0.4
            mp, rho_p = arm('perp', DOSE_PERP, L)
            dm_p = float(np.mean(mp - mb0))
            # scale@fixed
            ms, rho_s = arm('scale', C_FIXED, L)
            dm_s = float(np.mean(ms - mb0))
            # scale@c_L descriptive
            c_L = float(np.mean(rho_p))
            ms2, _ = arm('scale', c_L, L)
            dm_s2 = float(np.mean(ms2 - mb0))
            rows[L] = dict(
                dm_perp=round(dm_p, 4), dm_scale_fixed=round(dm_s, 4),
                dm_scale_cL=round(dm_s2, 4), c_L=round(c_L, 4),
                rho_perp_med=round(float(np.median(rho_p)), 4),
                rho_fixed_dev=round(float(np.max(np.abs(rho_s - C_FIXED))),
                                    6))
            log(f'L{L}: perp={dm_p:+.4f} scaleF={dm_s:+.4f} '
                f'scaleL={dm_s2:+.4f} c_L={c_L:.4f}')
        # G-A0 determinism: L34 perp double-run (margins bitwise)
        if not smoke:
            mp1, _ = arm('perp', DOSE_PERP, 34)
            mp2, _ = arm('perp', DOSE_PERP, 34)
            dev = float(np.max(np.abs(mp1 - mp2)))
            assert dev == 0.0, f'G-A0 dev={dev}'
            log('G-A0 determinism dev=0 ok')
        cap['stageB'] = {str(L): v for L, v in rows.items()}
        with open(RES / 'capture.json', 'w', encoding='utf-8') as fh:
            json.dump(cap, fh, ensure_ascii=False, indent=1, default=float)

        # G-A1 perp anchor at L34
        if not smoke and 34 in rows:
            dev = abs(rows[34]['dm_perp'] - PERP04_ANCHOR)
            assert dev < 0.02, f'G-A1 perp@L34 {rows[34]["dm_perp"]}'
            log(f'G-A1 perp@L34 anchor ok (dev={dev:.5f})')
    finally:
        model.close()
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    return cap, es


def verdict(cap, smoke):
    if smoke:
        return 'SMOKE-SKIP', {}
    rows = {int(L): v for L, v in cap['stageB'].items()}
    gzs = {int(L): z for L, z in cap['stageA']['gap_z'].items()}
    layers = sorted(rows)
    dm_s = np.array([rows[L]['dm_scale_fixed'] for L in layers])
    dm_p = np.array([rows[L]['dm_perp'] for L in layers])
    gz = np.array([abs(gzs[L]) for L in layers])
    fails = []
    # G-DOSE
    devmax = max(rows[L]['rho_fixed_dev'] for L in layers)
    if not devmax < 1e-3:
        fails.append(f'G-DOSE({devmax})')
    rho_p_var = (max(rows[L]['rho_perp_med'] for L in layers)
                 - min(rows[L]['rho_perp_med'] for L in layers))
    # no-effect guard
    n_noeff = int((np.abs(dm_s) < NOEFF_THR).sum())
    if n_noeff >= NOEFF_N:
        return 'T4_GLM_NO_PERTURB_EFFECT', dict(
            fails=fails, n_noeff=n_noeff, rho_p_var=round(rho_p_var, 4))
    # G-L1 law
    rho1, p1 = spearman_perm(dm_s, gz)
    g_l1 = bool(rho1 >= G_LAW and p1 < 0.05)
    # G-L2 covariance
    rho2, p2 = spearman_perm(dm_s, dm_p)
    g_l2 = bool(abs(rho2) >= G_COVAR and p2 < 0.05)
    if not g_l1:
        if rho1 <= -G_LAW and p1 < 0.05:
            name = 'T4_GLM_LAW_REVERSED'
        else:
            name = 'T4_GLM_LAW_FAIL'
    elif not g_l2:
        name = 'T4_GLM_LAW_HOLD_NOCOVAR'
    else:
        name = 'T4_GLM_LAW_HOLD'
    stats = dict(gap_z_profile={str(L): round(gzs[L], 2)
                                for L in layers},
                 dm_scale_fixed=[round(x, 4) for x in dm_s],
                 dm_perp=[round(x, 4) for x in dm_p],
                 law_rho=round(rho1, 3), law_p=round(p1, 4),
                 covar_rho=round(rho2, 3), covar_p=round(p2, 4),
                 g_l1=g_l1, g_l2=g_l2,
                 rho_perp_var=round(rho_p_var, 4), fails=fails)
    return name, stats


def extend():
    """v1.3 power extension: run arms for new layers only, merge into
    capture.json, recompute Stage A on LAYERS_EXT, verdict offline."""
    import torch
    from kv_bf_glm9 import Engine
    cap = json.loads((RES / 'capture.json').read_text(encoding='utf-8'))
    assert 'stageB' in cap, 'capture missing stageB'
    gaps, gzs = gap_profile_glm(LAYERS_EXT)
    cap['stageA'] = dict(gaps={str(L): gaps[L] for L in LAYERS_EXT},
                         gap_z={str(L): gzs[L] for L in LAYERS_EXT},
                         note='v1.3 recomputed on LAYERS_EXT (perm noise '
                              'on shared layers, seed unchanged)')
    m20 = json.loads((P53.SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    cloze = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    new_layers = [L for L in LAYERS_EXT if str(L) not in cap['stageB']]
    log(f'extend: new layers={new_layers}')
    model = Engine()
    try:
        u, _ = P53.load_axis()
        cand = [model.tok.encode(g, add_special_tokens=False)[0]
                for g in P53.PARENTS]
        ut = torch.from_numpy(np.ascontiguousarray(
            np.asarray(u, dtype=np.float32))).to('cuda')
        arm = make_arm(model, cloze, es, e2g, cand, ut)
        mb0, _ = arm('none', 0.0, 0)
        a0 = float(np.mean(mb0))
        log(f'A0={a0:.4f}')
        assert abs(a0 - A0_ANCHOR) < 0.02, f'G-A1 A0 {a0}'
        # consistency: rerun one old layer (L20 perp) vs capture
        old = cap['stageB']['20']['dm_perp']
        mp, _ = arm('perp', DOSE_PERP, 20)
        dm_chk = float(np.mean(mp - mb0))
        dev = abs(dm_chk - old)
        assert dev < 0.03, f'extend consistency L20 {dm_chk} vs {old}'
        log(f'extend consistency L20 perp: {dm_chk:+.4f} vs {old:+.4f} '
            f'(dev={dev:.4f}) ok')
        for L in new_layers:
            mp, rho_p = arm('perp', DOSE_PERP, L)
            dm_p = float(np.mean(mp - mb0))
            ms, rho_s = arm('scale', C_FIXED, L)
            dm_s = float(np.mean(ms - mb0))
            c_L = float(np.mean(rho_p))
            ms2, _ = arm('scale', c_L, L)
            dm_s2 = float(np.mean(ms2 - mb0))
            cap['stageB'][str(L)] = dict(
                dm_perp=round(dm_p, 4), dm_scale_fixed=round(dm_s, 4),
                dm_scale_cL=round(dm_s2, 4), c_L=round(c_L, 4),
                rho_perp_med=round(float(np.median(rho_p)), 4),
                rho_fixed_dev=round(float(np.max(np.abs(
                    rho_s - C_FIXED))), 6))
            log(f'L{L}: perp={dm_p:+.4f} scaleF={dm_s:+.4f} '
                f'scaleL={dm_s2:+.4f} c_L={c_L:.4f}')
    finally:
        model.close()
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    with open(RES / 'capture.json', 'w', encoding='utf-8') as fh:
        json.dump(cap, fh, ensure_ascii=False, indent=1, default=float)
    name, stats = verdict(cap, False)
    report = dict(verdict=name, **stats, layers=LAYERS_EXT,
                  c_fixed=C_FIXED, dose_perp=DOSE_PERP,
                  prereg='PREREG_v1.md', seed=SEED, extended=True)
    with open(RES / 'report_main.json', 'w', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1, default=float)
    log(f'VERDICT: {name}')
    log(f'stats: {json.dumps(stats, default=float)}')
    return name


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else ''
    if stage == 'selftest':
        log('selftest: law math + verdict branches')
        rng = np.random.default_rng(SEED)
        # law: dm proportional to |gap z| -> spearman=1
        x = np.arange(9, dtype=float)
        y = 2.0 * x + rng.normal(scale=0.1, size=9)
        r, p = spearman_perm(x, y, n_perm=200)
        assert r > 0.95 and p < 0.01, (r, p)
        # no-effect branch
        rows = {L: dict(dm_scale_fixed=0.001, dm_perp=0.0,
                        rho_fixed_dev=0.0, rho_perp_med=0.6)
                for L in LAYERS}
        cap = dict(stageA=dict(gap_z={str(L): -4.0 for L in LAYERS}),
                   stageB={str(L): v for L, v in rows.items()})
        v, st = verdict(cap, False)
        assert v == 'T4_GLM_NO_PERTURB_EFFECT', v
        json.dumps(dict(a=float(np.float64(1.0))))
        log('selftest OK')
    elif stage == 'smoke':
        cap, es = main(smoke=True)
        log(f'smoke OK n_es={len(es)}')
    elif stage == 'main':
        cap, es = main(smoke=False)
        name, stats = verdict(cap, False)
        report = dict(verdict=name, **stats,
                      layers=LAYERS, c_fixed=C_FIXED,
                      dose_perp=DOSE_PERP, prereg='PREREG_v1.md',
                      seed=SEED)
        with open(RES / 'report_main.json', 'w', encoding='utf-8') as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1,
                      default=float)
        log(f'VERDICT: {name}')
        log(f'stats: {json.dumps(stats, default=float)}')
    elif stage == 'verdict':
        # offline verdict from capture.json (zero GPU, P4239 discipline)
        cap = json.loads((RES / 'capture.json').read_text(
            encoding='utf-8'))
        assert 'stageB' in cap and 'stageA' in cap, 'capture incomplete'
        name, stats = verdict(cap, False)
        report = dict(verdict=name, **stats,
                      layers=LAYERS, c_fixed=C_FIXED,
                      dose_perp=DOSE_PERP, prereg='PREREG_v1.md',
                      seed=SEED, offline=True)
        with open(RES / 'report_main.json', 'w', encoding='utf-8') as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1,
                      default=float)
        log(f'VERDICT: {name}')
        log(f'stats: {json.dumps(stats, default=float)}')
    elif stage == 'extend':
        extend()
    else:
        print('usage: p4251_t4_glm_law.py '
              '[selftest|smoke|main|verdict|extend]')
