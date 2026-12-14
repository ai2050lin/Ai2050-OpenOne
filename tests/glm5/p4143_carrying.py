"""P4143: G-L4 non-specific carrying attribution via layered injection.

Upstream: P4142 LOCKBOX2_PARTIAL, G-L4 failed 3/4 families (wrong/random
donors reproduce 40-70% of main-arm effect). Question: WHAT carries the
FULL swap effect -- family-specific direction content, or non-specific
structure (norm profile / last-position / low-rank / late layers)?
Method: injection-variant ladder per family on P4142 (opened) materials:
full / norm-only / lastpos / meanpos / late_band / early_band / row30_only.
Plus NUM G-L4 marginal-fail recheck: all 3 wrong arms + pair bootstrap CI.
Model: qwen3-14b, M132 frozen swap machinery. PREREG_v1 frozen.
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

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4143_carrying')
MAT = M142.MAT
ROW = 29                                    # row30 layer index (P4142 same)
SEED = 4143
LATE_FROM = 20                              # layer index >= 20 = late band
N_BOOT = 2000
L4_RATIO = 0.5

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def build_norm_variant(don_states, recip_states):
    """Rescale recipient states per (layer, col) to donor ensemble mean norm
    profile. No donor direction content."""
    # per-sample vector norms -> (n, L, suf); ensemble mean -> (L, suf)
    prof = np.linalg.norm(don_states, axis=-1).mean(0)
    rn = np.linalg.norm(recip_states, axis=-1, keepdims=True) + 1e-12
    unit = recip_states / rn
    return (unit * prof[None, :, :, None]).astype(np.float32)


def build_band_variant(don_states, recip_states, lo, hi):
    """Donor at layer indices [lo, hi), recipient elsewhere."""
    dst = recip_states.copy()
    dst[:, lo:hi] = don_states[:, lo:hi]
    return dst.astype(np.float32)


def build_row30_variant(don_states, recip_states):
    dst = recip_states.copy()
    dst[:, ROW:ROW + 1] = don_states[:, ROW:ROW + 1]
    return dst.astype(np.float32)


def build_meanpos_variant(don_states, recip_states):
    """Per-layer across-position mean broadcast (keep layer magnitude+dir)."""
    mp = don_states.mean(axis=2, keepdims=True)        # (n,40,1,W)
    return np.broadcast_to(mp, don_states.shape).astype(np.float32)


def fit_cols(donor_cols, target_cols):
    """Index-array trim/pad (negative slicing banned, P4142 incident 3)."""
    if donor_cols >= target_cols:
        return np.arange(target_cols)
    return np.resize(np.arange(donor_cols), target_cols)


def build_wrong_dst(st_other, n_lock, suf_len_recip):
    """Cross-family donor states aligned to recipient suffix width."""
    sd = st_other.shape[2]
    col_idx = fit_cols(sd, suf_len_recip)
    n_dw = st_other.shape[0] // 2
    return np.stack([st_other[2 * (i % n_dw)][:, col_idx, :]
                     for i in range(n_lock)]).astype(np.float32)


def per_pair_rec(g_swap, g_base_recip, nat):
    return (g_swap - g_base_recip) / (nat + 1e-12)


def bootstrap_ci(x, y, rng):
    """CI95 of mean(x) - mean(y) by pair resampling."""
    n = len(x)
    idx = rng.randint(0, n, size=(N_BOOT, n))
    d = x[idx].mean(1) - y[idx].mean(1)
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def run_smoke():
    # CPU: variant constructors + trim/pad both paths
    rng = np.random.RandomState(SEED)
    L, W = 40, 64
    don = rng.standard_normal((4, L, 7, W)).astype(np.float32)
    rec = rng.standard_normal((4, L, 7, W)).astype(np.float32)
    nv = build_norm_variant(don, rec)
    pn = np.linalg.norm(nv, axis=-1)
    pd = np.linalg.norm(don, axis=-1).mean(0)
    assert np.allclose(pn, pd[None], rtol=1e-4), 'norm profile mismatch'
    # direction preserved from recipient
    c = np.sum(nv * rec, -1) / (np.linalg.norm(nv, axis=-1)
                                * np.linalg.norm(rec, axis=-1) + 1e-12)
    assert c.min() > 0.999, 'norm variant changed direction'
    bv = build_band_variant(don, rec, LATE_FROM, L)
    assert np.allclose(bv[:, :LATE_FROM], rec[:, :LATE_FROM])
    assert np.allclose(bv[:, LATE_FROM:], don[:, LATE_FROM:])
    rv = build_row30_variant(don, rec)
    assert np.allclose(rv[:, ROW], don[:, ROW])
    assert np.allclose(np.delete(rv, ROW, axis=1),
                       np.delete(rec, ROW, axis=1))
    mv = build_meanpos_variant(don, rec)
    assert np.allclose(mv[:, :, 0], mv[:, :, 6])
    assert np.allclose(mv[:, :, 0], don.mean(2))
    # trim path (donor 7 -> target 5) and pad path (donor 4 -> target 6)
    assert fit_cols(7, 5).tolist() == [0, 1, 2, 3, 4]
    pc = fit_cols(4, 6)
    assert pc.tolist() == [0, 1, 2, 3, 0, 1]
    wd = build_wrong_dst(rng.standard_normal((8, L, 4, W)).astype(np.float32),
                         3, 6)
    assert wd.shape == (3, L, 6, W)
    log('selftest PASS (CPU variant constructors + trim/pad paths)')
    # GPU: tiny end-to-end on POL + one wrong-arm swap
    from kv_bf_qwen14 import Engine
    pool = json.load(open(MAT, encoding='utf-8'))['pool']
    model = Engine()
    fams = M142.build_family_materials(pool, model.tok)
    fam = fams['POL']
    texts = fam['seen'][:4]
    lg, st = M132._fwd_capture(model, texts, fam['suf_len'])
    assert st.shape == (4, M132.LAYERS, fam['suf_len'], 5120), st.shape
    lg2 = M132._fwd_swap(model, texts[1:2], st[0:1],
                         set(range(1, M132.LAYERS)), fam['suf_len'], 'all')
    assert np.isfinite(lg2).all()
    lg3 = M132._fwd_swap(model, texts[1:2], st[0:1],
                         set(range(1, M132.LAYERS)), fam['suf_len'], 'last')
    assert np.isfinite(lg3).all()
    log(f"smoke: suf_len POL={fam['suf_len']} swap all/last finite PASS")
    log('smoke PASS')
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


def run_main():
    t0 = time.time()
    from kv_bf_qwen14 import Engine
    pool = json.load(open(MAT, encoding='utf-8'))['pool']
    model = Engine()
    fams = M142.build_family_materials(pool, model.tok)
    rng = np.random.RandomState(SEED)

    report = {'phase': 4143, 'seed': SEED, 'row_layer': ROW,
              'materials_sha': json.load(open(MAT, encoding='utf-8'))
              ['pool_sha256'], 'families': {}}
    base_seen, st_seen, base_lock, st_lock = {}, {}, {}, {}
    for f in fams:
        base_seen[f], st_seen[f] = capture_family(model, fams[f],
                                                  fams[f]['seen'], f + '/seen')
        base_lock[f], st_lock[f] = capture_family(model, fams[f],
                                                  fams[f]['lock'], f + '/lock')

    for f in fams:
        fam = fams[f]
        n_lock = len(fam['lock']) // 2
        don_idx = [int(i % (len(fam['seen']) // 2)) for i in range(n_lock)]
        need = sorted(set(don_idx))
        dcache = {}
        for s in range(0, len(need), 16):
            ch = need[s:s + 16]
            _, stx = M132._fwd_capture(model, [fam['seen'][2 * d]
                                               for d in ch], fam['suf_len'])
            for k, d in enumerate(ch):
                dcache[d] = stx[k]
        dst_full = np.stack([dcache[i] for i in don_idx]).astype(np.float32)
        recip_rows = list(range(1, n_lock * 2, 2))
        recip_states = np.stack([st_lock[f][r] for r in recip_rows])
        rec_texts = [fam['lock'][r] for r in recip_rows]

        g_base = M142.gaps_of(fam, base_lock[f])[1::2]
        g_donor_nat = M142.gaps_of(fam, base_lock[f])[0::2]
        nat = float(g_donor_nat.mean() - g_base.mean())

        variants = {
            'full': dst_full,
            'norm': build_norm_variant(dst_full, recip_states),
            'meanpos': build_meanpos_variant(dst_full, recip_states),
            'late_band': build_band_variant(dst_full, recip_states,
                                            LATE_FROM, M132.LAYERS),
            'early_band': build_band_variant(dst_full, recip_states,
                                             0, LATE_FROM),
            'row30_only': build_row30_variant(dst_full, recip_states),
        }
        fr = {}
        for name, dst in variants.items():
            lg_v = M132._fwd_swap(model, rec_texts, dst,
                                  set(range(1, M132.LAYERS)),
                                  fam['suf_len'], 'all')
            g_v = M142.gaps_of(fam, lg_v)
            fr[name] = per_pair_rec(g_v, g_base, nat)
            log(f'{f}/{name}: rec={fr[name].mean():+.3f}')
        # lastpos via pos_mode='last' (donor last column only)
        lg_v = M132._fwd_swap(model, rec_texts, dst_full,
                              set(range(1, M132.LAYERS)),
                              fam['suf_len'], 'last')
        g_v = M142.gaps_of(fam, lg_v)
        fr['lastpos'] = per_pair_rec(g_v, g_base, nat)
        log(f'{f}/lastpos: rec={fr["lastpos"].mean():+.3f}')

        rec_full = abs(float(fr['full'].mean())) + 1e-12
        fracs = {k: float(fr[k].mean()) / rec_full for k in fr}
        # frozen classification tree
        if fracs['norm'] >= 0.5:
            profile = 'NORM_CARRIER'
        elif fracs['lastpos'] >= 0.7:
            profile = 'POSITION_TAIL'
        elif fracs['late_band'] >= 0.7 and fracs['early_band'] <= 0.4:
            profile = 'LATE_DOMINANT'
        else:
            profile = 'DISTRIBUTED'
        report['families'][f] = {
            'nat_gap_lock': nat,
            'rec_mean': {k: float(v.mean()) for k, v in fr.items()},
            'rec_frac': fracs,
            'profile': profile,
            'per_pair': {k: [float(x) for x in v] for k, v in fr.items()},
        }
        log(f'{f}: profile={profile} fracs=' +
            ' '.join(f'{k}={v:+.2f}' for k, v in fracs.items()))

    # ---------- NUM G-L4 marginal recheck: all 3 wrong arms ----------
    f = 'NUM'
    fam = fams[f]
    n_lock = len(fam['lock']) // 2
    don_idx = [int(i % (len(fam['seen']) // 2)) for i in range(n_lock)]
    need = sorted(set(don_idx))
    dcache = {}
    for s in range(0, len(need), 16):
        ch = need[s:s + 16]
        _, stx = M132._fwd_capture(model, [fam['seen'][2 * d] for d in ch],
                                   fam['suf_len'])
        for k, d in enumerate(ch):
            dcache[d] = stx[k]
    dst_full = np.stack([dcache[i] for i in don_idx]).astype(np.float32)
    rec_rows = list(range(1, n_lock * 2, 2))
    rec_texts = [fam['lock'][r] for r in rec_rows]
    g_base = M142.gaps_of(fam, base_lock[f])[1::2]
    g_donor_nat = M142.gaps_of(fam, base_lock[f])[0::2]
    nat = float(g_donor_nat.mean() - g_base.mean())
    lg_m = M132._fwd_swap(model, rec_texts, dst_full,
                          set(range(1, M132.LAYERS)), fam['suf_len'], 'all')
    x_main = per_pair_rec(M142.gaps_of(fam, lg_m), g_base, nat)
    recheck = {'rec_main': float(x_main.mean()), 'arms': {}}
    n_pass_arms = 0
    worst = None
    for g_name in [g for g in fams if g != f]:
        dst_w = build_wrong_dst(st_seen[g_name], n_lock, fam['suf_len'])
        lg_w = M132._fwd_swap(model, rec_texts, dst_w,
                              set(range(1, M132.LAYERS)),
                              fam['suf_len'], 'all')
        x_w = per_pair_rec(M142.gaps_of(fam, lg_w), g_base, nat)
        lo, hi = bootstrap_ci(x_main, x_w, rng)
        gate = L4_RATIO * abs(float(x_main.mean()))
        ok = abs(float(x_w.mean())) <= gate
        n_pass_arms += 1 if ok else 0
        recheck['arms'][g_name] = {
            'rec_wrong': float(x_w.mean()), 'within_gate': bool(ok),
            'ci_main_minus_wrong': [lo, hi]}
        if worst is None or abs(float(x_w.mean())) > abs(worst[1]):
            worst = (g_name, float(x_w.mean()), (lo, hi))
        log(f'NUM recheck arm {g_name}: rec_wrong={x_w.mean():+.3f} '
            f'(gate {gate:.3f}) CI=[{lo:+.3f},{hi:+.3f}]')
    lo, hi = worst[2]
    ci_excludes_0 = (lo > 0 or hi < 0)
    if n_pass_arms >= 2 and ci_excludes_0:
        num_verdict = 'NUM_GL4_RECHECK_PASS'
    else:
        num_verdict = 'NUM_GL4_RECHECK_FAIL_CONFIRMED'
    recheck['n_arms_within_gate'] = n_pass_arms
    recheck['worst_arm'] = {'name': worst[0], 'rec': worst[1],
                            'ci': list(worst[2])}
    recheck['verdict'] = num_verdict
    report['num_recheck'] = recheck
    log(f'NUM recheck: {num_verdict} ({n_pass_arms}/3 arms within gate)')

    profiles = [report['families'][f]['profile'] for f in fams]
    verdict = 'CARRYING_ATTRIBUTED_' + '_'.join(sorted(set(profiles)))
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
