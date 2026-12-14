"""P4145: tail-channel direction decomposition (generic axis extraction).

Upstream: P4143 CARRYING_ATTRIBUTED_POSITION_TAIL -> next #1; P4144 v3.6
sec.5 #1. Question: is the wrong-arm (non-specific) carrying of the tail
channel carried by a CROSS-FAMILY GENERIC direction (g-hat, LOO-estimated
from other families' centroid deltas), with family-specific content in the
rest? Method: 6-arm last-column injection ladder per family (full_last /
main_gen / main_nogen / wrong_full_last / wrong_gen / wrong_nogen), gates
W1 (wrong_gen >= 0.5 x wrong anchor) and W2 (main_nogen >= 0.5 x full).
Verdict: GENERIC_AXIS_DECOMPOSED / _PARTIAL / _FAIL.
Model: qwen3-14b, M142 frames v2 + M132 swap. PREREG_v1 frozen.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4142_lockbox2_exam as M142          # frozen materials + frames v2
import p4132_syn_ladder as M132             # frozen swap machinery

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4145_tail_decomp')
MAT = M142.MAT
ROW = 29                                    # row30 layer index (P4142/43 same)
SEED = 4145
GATE = 0.5

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def unit(v):
    n = np.linalg.norm(v)
    return v / (n + 1e-12)


def split_gen_rest3(d3, g_hat):
    """Per-layer split of last-column deltas (n, L, W) along one generic
    direction g_hat (W,): coefficient computed per layer independently."""
    coef = np.einsum('nlw,w->nl', d3, g_hat)          # (n, L)
    gen = coef[:, :, None] * g_hat[None, None, :]
    return gen, d3 - gen


def build_component_dst(recip_states, comps_last):
    """Absolute last-column states = recip_last + component (all layers).
    comps_last: (n, LAYERS, W) component part of the donor-minus-recipient
    last-column deltas."""
    dst = recip_states.copy()
    dst[:, :, -1, :] = recip_states[:, :, -1, :] + comps_last
    return dst.astype(np.float32)


def run_smoke():
    # CPU: decomposition math + LOO independence + absolute-state construction
    rng = np.random.RandomState(SEED)
    n, L, W = 6, 40, 64
    d = rng.standard_normal((n, L, W)).astype(np.float32)
    g = unit(rng.standard_normal(W).astype(np.float32))
    gen, rest = split_gen_rest3(d, g)
    # reconstruction + per-layer orthogonality
    assert np.allclose(gen + rest, d, atol=1e-5), 'split not additive'
    c = np.einsum('nlw,nlw->nl', rest, gen) / (
        np.linalg.norm(rest, axis=-1) * np.linalg.norm(gen, axis=-1) + 1e-12)
    assert np.abs(c).max() < 1e-4, 'rest not orthogonal to gen per layer'
    assert np.allclose(np.einsum('nlw,w->nl', gen, g),
                       np.einsum('nlw,w->nl', d, g), atol=1e-5)
    # LOO independence: g_hat_f built from other families only
    cells = [unit(rng.standard_normal(W)) for _ in range(4)]
    for f in range(4):
        gh = unit(np.mean([cells[i] for i in range(4) if i != f], axis=0))
        assert not np.allclose(gh, cells[f]), 'LOO leaked target family'
    # component dst construction (absolute, last column only touched)
    recip = rng.standard_normal((3, L, 5, W)).astype(np.float32)
    comp = 0.3 * rng.standard_normal((3, L, W)).astype(np.float32)
    dst = build_component_dst(recip, comp)
    assert np.allclose(dst[:, :, :-1, :], recip[:, :, :-1, :])
    assert np.allclose(dst[:, :, -1, :], recip[:, :, -1, :] + comp, atol=1e-5)
    log('selftest PASS (split additive/orthogonal, LOO, absolute-state)')
    # GPU: tiny end-to-end swap with component dst
    from kv_bf_qwen14 import Engine
    pool = json.load(open(MAT, encoding='utf-8'))['pool']
    model = Engine()
    fams = M142.build_family_materials(pool, model.tok)
    fam = fams['POL']
    texts = fam['seen'][:4]
    lg, st = M132._fwd_capture(model, texts, fam['suf_len'])
    assert st.shape == (4, M132.LAYERS, fam['suf_len'], 5120)
    # donor last-column delta for pair 0
    dl = st[0, :, -1, :] - st[1, :, -1, :]
    dst = build_component_dst(st[1:2], (0.5 * dl)[None])
    lg2 = M132._fwd_swap(model, texts[1:2], dst,
                         set(range(1, M132.LAYERS)), fam['suf_len'], 'last')
    assert np.isfinite(lg2).all()
    log('smoke PASS (component-dst swap finite)')
    return True


def capture_family(model, fam, texts, tag=''):
    lg_all, st_all = [], []
    n = len(texts)
    for s in range(0, n, 16):
        lg, st = M132._fwd_capture(model, texts[s:s + 16], fam['suf_len'])
        lg_all.append(lg)
        st_all.append(st)
        log(f'capture {tag} {s + len(lg)}/{n}')
    return np.concatenate(lg_all), np.concatenate(st_all)


def donor_cache(model, fam, idx_list, tag=''):
    need = sorted(set(idx_list))
    dcache = {}
    for s in range(0, len(need), 16):
        ch = need[s:s + 16]
        _, stx = M132._fwd_capture(model, [fam['seen'][2 * d] for d in ch],
                                   fam['suf_len'])
        for k, d in enumerate(ch):
            dcache[d] = stx[k]
        log(f'donor capture {tag} {s + len(ch)}/{len(need)}')
    return dcache


def run_main():
    t0 = time.time()
    from kv_bf_qwen14 import Engine
    pool = json.load(open(MAT, encoding='utf-8'))['pool']
    model = Engine()
    fams = M142.build_family_materials(pool, model.tok)
    order = list(fams)                      # POL, TENSE, NUM, CLS
    rng = np.random.RandomState(SEED)

    report = {'phase': 4145, 'seed': SEED, 'row_layer': ROW,
              'materials_sha': json.load(open(MAT, encoding='utf-8'))
              ['pool_sha256'], 'families': {}, 'geometry': {}}

    # ---------- capture ----------
    st_seen, st_lock, base_lock = {}, {}, {}
    for f in order:
        _, st_seen[f] = capture_family(model, fams[f], fams[f]['seen'],
                                       f + '/seen')
        base_lock[f], st_lock[f] = capture_family(model, fams[f],
                                                  fams[f]['lock'], f + '/lock')

    # ---------- geometry ----------
    d_seen = {}
    for f in order:
        n2 = st_seen[f].shape[0] // 2
        d_seen[f] = (st_seen[f][0::2, ROW, -1]
                     - st_seen[f][1::2, ROW, -1]).astype(np.float32)
    cells = {f: unit(d_seen[f].mean(0)) for f in order}
    g_hat = {}
    lam = {}
    for f in order:
        others = [cells[g] for g in order if g != f]
        g_hat[f] = unit(np.mean(others, axis=0))
        lam[f] = float(cells[f] @ g_hat[f])
        report['geometry'][f] = {'lambda_geom': lam[f]}
    # PC structure per family
    for f in order:
        X = d_seen[f] - d_seen[f].mean(0, keepdims=True)
        # SVD on n x d (n=37/8 << 5120)
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        ev = S ** 2
        tot = ev.sum() + 1e-12
        pr = float(tot ** 2 / (ev ** 2).sum() + 1e-12)
        pc1 = Vt[0]
        report['geometry'][f].update({
            'pc_var_share': [float(x) for x in ev[:5] / tot],
            'participation_ratio': pr,
            'cos_dcell_pc1': float(abs(cells[f] @ pc1)),
        })
        log(f'{f}: lambda={lam[f]:+.3f} PR={pr:.2f} '
            f'cos(d_cell,PC1)={report["geometry"][f]["cos_dcell_pc1"]:.3f} '
            f'ev1-3={[round(x, 3) for x in report["geometry"][f]["pc_var_share"][:3]]}')

    # ---------- injection ladder ----------
    for fi, f in enumerate(order):
        fam = fams[f]
        n_lock = len(fam['lock']) // 2
        n_seen = len(fam['seen']) // 2
        don_idx = [int(i % n_seen) for i in range(n_lock)]
        dcache = donor_cache(model, fam, don_idx, f)
        don_full = np.stack([dcache[i] for i in don_idx]).astype(np.float32)
        recip_rows = list(range(1, n_lock * 2, 2))
        recip_states = np.stack([st_lock[f][r] for r in recip_rows])
        rec_texts = [fam['lock'][r] for r in recip_rows]
        L = M132.LAYERS
        # donor last-col deltas (all layers), recipient last-col states
        don_last = don_full[:, :, -1, :]                    # (n, L, W)
        rec_last = recip_states[:, :, -1, :]
        dl = don_last - rec_last
        gH = g_hat[f]
        gen_dl, rest_dl = split_gen_rest3(dl, gH)

        g_base = M142.gaps_of(fam, base_lock[f])[1::2]
        nat = float(M142.gaps_of(fam, base_lock[f])[0::2].mean()
                    - g_base.mean())

        def swap(dst):
            lg = M132._fwd_swap(model, rec_texts, dst,
                                set(range(1, L)), fam['suf_len'], 'last')
            return (M142.gaps_of(fam, lg) - g_base) / (nat + 1e-12)

        arms = {}
        arms['full_last'] = swap(don_full)                  # anchor (abs last col)
        arms['main_gen'] = swap(build_component_dst(recip_states, gen_dl))
        arms['main_nogen'] = swap(build_component_dst(recip_states, rest_dl))
        # wrong arm = cyclic next family (P4142/43 same donor)
        g_name = order[(fi + 1) % len(order)]
        # capture wrong-arm donors, trim/pad columns to recipient suf_len
        sd = st_seen[g_name].shape[2]
        sr = fam['suf_len']
        col_idx = np.resize(np.arange(sd), sr)
        n_dw = st_seen[g_name].shape[0] // 2
        dst_w = np.stack([st_seen[g_name][2 * (i % n_dw)][:, col_idx, :]
                          for i in range(n_lock)]).astype(np.float32)
        wrong_last = dst_w[:, :, -1, :]                     # (n, L, W)
        # wrong-arm delta = wrong donor last state minus recipient last state
        # (state arithmetic on the injected site, same convention as main arms)
        dwl = wrong_last - recip_states[:, :, -1, :]
        gen_w, rest_w = split_gen_rest3(dwl, gH)
        arms['wrong_full_last'] = swap(dst_w)
        arms['wrong_gen'] = swap(build_component_dst(recip_states, gen_w))
        arms['wrong_nogen'] = swap(build_component_dst(recip_states, rest_w))

        fr = {k: float(v.mean()) for k, v in arms.items()}
        # frozen gates
        w1 = bool(abs(fr['wrong_gen']) >= GATE * abs(fr['wrong_full_last']))
        w2 = bool(abs(fr['main_nogen']) >= GATE * abs(fr['full_last']))
        n_pass = int(w1) + int(w2)
        verdict = ('GENERIC_AXIS_DECOMPOSED' if n_pass == 2 else
                   'GENERIC_AXIS_PARTIAL' if n_pass == 1 else
                   'GENERIC_AXIS_FAIL')
        report['families'][f] = {
            'nat_gap_lock': nat, 'rec_mean': fr,
            'W1_wrong_gen': w1, 'W2_main_nogen': w2,
            'verdict': verdict,
            'per_pair': {k: [float(x) for x in v] for k, v in arms.items()},
        }
        log(f'{f}: ' + ' '.join(f'{k}={v:+.3f}' for k, v in fr.items()) +
            f' | W1={w1} W2={w2} => {verdict}')

    vs = [report['families'][f]['verdict'] for f in order]
    n_dec = sum(1 for v in vs if v == 'GENERIC_AXIS_DECOMPOSED')
    if n_dec == len(order):
        verdict = 'TAIL_DECOMP_ALL_DECOMPOSED'
    elif n_dec == 0:
        verdict = 'TAIL_DECOMP_FAIL'
    else:
        verdict = f'TAIL_DECOMP_MIXED_{n_dec}of{len(order)}'
    log(f'VERDICT: {verdict}')
    report.update({'verdict': verdict, 'elapsed_s': time.time() - t0})
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['smoke', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
    suffix = '' if a.stage == 'main' else '_smoke'
    with open(os.path.join(RES, f'run_log{suffix}.txt'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


if __name__ == '__main__':
    main()
