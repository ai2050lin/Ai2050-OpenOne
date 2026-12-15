# -*- coding: utf-8 -*-
"""P4189 CARRY main: endpoint-level specific-carrying decomposition
(PREREG_CARRY_v1, gates G-C1..C5 frozen in P4184; zero-GPU preflight
P4187 passed with trajectory anchor DEGRADED -> recomputed here live).

W-line nonmu three-arm template (P4165) applied at the ENDPOINT level.
Per family (POL/TENSE/NUM/CLS, M142 lock frames, seen donors -> lock
B-row recipients, glm4-9b):
  Dp[i] = donor A-row state field - recipient B-row state field (last
  content column, per layer);  muhat = per-layer unit axis of the donor
  pair-delta mean field;
  par   = (Dp . muhat) muhat           -> B-mu (axis component)
  nonmu = Dp - par                     -> B-nonmu (residual component)
  NUM only: top1_comp = (nonmu . t1) t1 per layer, t1 = frozen NUM_top1
            direction (P4176 npz, P4169 ordering: mu first, then top1);
            rest = nonmu - top1_comp   -> B-nonmu for NUM, B-top1 arm.
  B-full: donor absolute state trajectory swap (P4151/P4165 convention,
          M132 _fwd_swap layers 1..39 'last')  -> upper anchor.
  B-rand: matched-norm random x5 (P4149 matched_random vs mu_delta).
  Injection channel: P4149 late-band x last-suffix-column (build_dst +
  full-trajectory swap); dose alpha in {0.5,1.0,2.0} multiplies the
  component field (P4149/P4165 operative convention: alpha x field;
  registered interpretation - the sigma mention in the frozen text is
  inherited from D2C's single-vector protocol, gates are within-arm
  ratios and scale-invariant).
  Endpoint: logit gap (P4165 convention), restore = (g2 - g_rec_base)/nat
  displacement convention (P4143 rule).

Gates (frozen; primary evaluation at alpha=1.0):
  G-C1 axis-dominant: B-mu >= 0.5 x B-full in >= 2/3 of POL/TENSE/CLS;
  G-C2 residual inert: B-nonmu <= 0.25 x B-full in the same 2/3;
  G-C3 NUM: B-top1 >= 0.5 x B-full AND B-mu < 0.25 x B-full
        -> NUM_TOP1_CARRIER; elif B-mu >= 0.5 x B-full -> NUM_MUDIV;
        else NUM_DIVERGENT (trajectory-endpoint divergence registered);
  G-C4 clean null: median(all B-rand per-entity rec) / pooled mean
        B-full <= 0.1;
  G-C5 anchor: pooled mean B-full >= 0.9 (per-family reported;
        P4165 trajectory values are the comparability reference).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4132_syn_ladder as M132          # noqa: E402
import p4142_lockbox2_exam as M142       # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4189_carry_main')
MAT = os.path.join(RES, 'p4142_lockbox2', 'materials_frozen_v1.json')

ORDER = ['POL', 'TENSE', 'NUM', 'CLS']
NAT_GATE = {'POL': 0.1, 'TENSE': 0.3, 'NUM': 0.3, 'CLS': 0.05}
DOSES = [0.5, 1.0, 2.0]
N_RAND = 5
LAYERS = 40
SEED = 4189
ANCHOR_FAMS = ['POL', 'TENSE', 'CLS']   # G-C1/G-C2 judgement set

SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def unit(x):
    return x / (np.linalg.norm(x) + 1e-12)


def matched_random(rng, field):
    """P4149 convention: random field with the same per-layer norm
    profile as `field` (L, W)."""
    r = rng.standard_normal(field.shape).astype(np.float32)
    tgt = np.linalg.norm(field, axis=1)
    cur = np.linalg.norm(r, axis=1) + 1e-12
    return (r * (tgt / cur)[:, None]).astype(np.float32)


def run_selftest():
    rng = np.random.default_rng(SEED)
    res = {}
    # s1: decomposition identity + ordered orthogonalization (NUM)
    L, W = 6, 32
    Dp = rng.standard_normal((4, L, W))
    mu = rng.standard_normal((L, W))
    muhat = unit(mu[0])
    par = (Dp * muhat[None]).sum(-1, keepdims=True) * muhat[None]
    nonmu = Dp - par
    assert np.allclose(par + nonmu, Dp, atol=1e-10)
    assert np.abs((par * nonmu).sum(-1)).max() < 1e-8
    t1 = unit(rng.standard_normal(W))
    t1 = unit(t1 - (t1 @ muhat) * muhat)          # top1 orth to axis
    top1c = (nonmu * t1[None]).sum(-1, keepdims=True) * t1[None]
    rest = nonmu - top1c
    assert np.abs((top1c * rest).sum(-1)).max() < 1e-8
    assert np.allclose(top1c + rest, nonmu, atol=1e-10)
    res['s1_decomp'] = 'ok'
    # s2: matched-random norm profile
    fld = rng.standard_normal((L, W)).astype(np.float32) * np.linspace(
        1, 5, L)[:, None].astype(np.float32)
    r = matched_random(rng, fld)
    assert np.allclose(np.linalg.norm(r, axis=1),
                       np.linalg.norm(fld, axis=1), rtol=1e-4)
    res['s2_rand'] = 'ok'
    # s3: restore displacement formula
    g2 = np.array([1.0, 2.0, 3.0])
    out = (g2 - 2.0) / (1.0 + 1e-12)
    assert np.allclose(out, [-1.0, 0.0, 1.0])
    res['s3_restore'] = 'ok'
    log('selftest PASS: ' + json.dumps(res))
    return res


def probe_ids(fam, tok):
    out = {}
    for side in ('A', 'B'):
        ids = [tok.encode(w, add_special_tokens=False)[0]
               for w in fam[side]
               if len(tok.encode(w, add_special_tokens=False)) == 1]
        assert len(ids) >= 1, f'{side} no probes'
        out[side] = ids
    return out


def run_family(model, fams, tok, f, rng, t1_frozen):
    fam = fams[f]
    pid = probe_ids(fam, tok)
    aid, bid = pid['A'], pid['B']
    n_r_full = len(fam['lock']) // 2
    n_s_full = len(fam['seen']) // 2
    n_r = min(n_r_full, 8) if SMOKE else n_r_full
    n_s = min(n_s_full, 8) if SMOKE else n_s_full
    lock_texts = fam['lock'][:2 * n_r]
    seen_texts = fam['seen'][:2 * n_s]

    log(f'{f}: capture seen {2 * n_s}')
    _, st_seen = M142.capture_family(model, fam, seen_texts, f + '/seen')
    log(f'{f}: capture lock {2 * n_r}')
    base_lg, st_lock = M142.capture_family(model, fam, lock_texts,
                                           f + '/lock')
    st_seen = st_seen[:, :, -1, :].astype(np.float32)   # (2n_s,L,W)
    st_lock = st_lock[:, :, -1, :].astype(np.float32)

    g = base_lg[:, aid].mean(1) - base_lg[:, bid].mean(1)
    nat = float(g[0::2].mean() - g[1::2].mean())
    g_rec_base = float(g[1::2].mean())
    ok = nat >= NAT_GATE[f]
    log(f'{f} precheck nat={nat:.3f} gate={NAT_GATE[f]} pass={ok}')
    if not ok:
        return {'aborted': True, 'reason': 'nat gate', 'nat': nat}

    rec_states = st_lock[1::2]                          # (n_r,L,W)
    rec_texts = [lock_texts[r] for r in range(1, 2 * n_r, 2)]
    D_pair_donor = st_seen[0::2]                        # donor A rows
    mu_delta = (st_seen[0::2] - st_seen[1::2]).mean(0)  # (L,W)
    nmu = np.linalg.norm(mu_delta, axis=1) + 1e-12
    muhat = (mu_delta / nmu[:, None]).astype(np.float32)

    Dp = np.stack([D_pair_donor[i % n_s] - rec_states[i]
                   for i in range(n_r)]).astype(np.float32)
    par = ((Dp * muhat[None]).sum(-1, keepdims=True) * muhat[None])
    nonmu = Dp - par
    t1_cross = 0.0
    if f == 'NUM':
        t1_cross = float(np.abs(
            (t1_frozen.astype(np.float64)
             * muhat.astype(np.float64)).sum(-1)
            / (np.linalg.norm(t1_frozen) + 1e-12)).max())
        log(f'{f} top1-vs-axis max |cos| per layer = {t1_cross:.4f}')
        top1c = ((nonmu * t1_frozen[None]).sum(-1, keepdims=True)
                 * t1_frozen[None])
        rest = nonmu - top1c
    else:
        top1c, rest = None, nonmu

    def swap(comp):
        # comp (n_r, L, W) added to recipient last-col trajectory;
        # expand to (n, L, 1, W) for M132 _fwd_swap 'last' mode
        dst = (rec_states + comp)[:, :, None, :]
        lgs = []
        for s in range(0, n_r, 16):
            lgs.append(M132._fwd_swap(model, rec_texts[s:s + 16],
                                      np.ascontiguousarray(dst[s:s + 16]),
                                      set(range(1, LAYERS)), fam['suf_len'],
                                      'last'))
        lg = np.concatenate(lgs, 0)
        g2 = lg[:, aid].mean(1) - lg[:, bid].mean(1)
        return (g2 - g_rec_base) / (nat + 1e-12)

    def swap_full():
        don = np.stack([D_pair_donor[i % n_s]
                        for i in range(n_r)]).astype(np.float32)
        don = don[:, :, None, :]                # (n, L, 1, W)
        lgs = []
        for s in range(0, n_r, 16):
            lgs.append(M132._fwd_swap(model, rec_texts[s:s + 16],
                                      np.ascontiguousarray(don[s:s + 16]),
                                      set(range(1, LAYERS)), fam['suf_len'],
                                      'last'))
        lg = np.concatenate(lgs, 0)
        g2 = lg[:, aid].mean(1) - lg[:, bid].mean(1)
        return (g2 - g_rec_base) / (nat + 1e-12)

    arms = {}
    for a in DOSES:
        arms[f'Bmu_a{a}'] = swap(a * par)
        log(f'{f} B-mu a={a}: rec={np.mean(arms[f"Bmu_a{a}"]):+.4f}')
        arms[f'Bnonmu_a{a}'] = swap(a * (rest if f == 'NUM' else nonmu))
        log(f'{f} B-nonmu a={a}: rec={np.mean(arms[f"Bnonmu_a{a}"]):+.4f}')
    if f == 'NUM':
        for a in DOSES:
            arms[f'Btop1_a{a}'] = swap(a * top1c)
            log(f'{f} B-top1 a={a}: rec={np.mean(arms[f"Btop1_a{a}"]):+.4f}')
    rand_recs = []
    for r_i in range(N_RAND):
        rv = matched_random(rng, mu_delta)
        arms[f'Brand_r{r_i}'] = swap(rv)
        rand_recs.extend([float(x) for x in arms[f'Brand_r{r_i}']])
        log(f'{f} B-rand r{r_i}: rec={np.mean(arms[f"Brand_r{r_i}"]):+.4f}')
    arms['Bfull'] = swap_full()
    log(f'{f} B-full: rec={np.mean(arms["Bfull"]):+.4f}')

    out = {'nat': nat, 'n_r': n_r,
           'axis_share': float((np.linalg.norm(par, axis=2) ** 2).sum()
                               / (np.linalg.norm(Dp, axis=2) ** 2).sum()),
           'top1_axis_cross': t1_cross,
           'arms': {k: [float(x) for x in v] for k, v in arms.items()},
           'rand_recs': rand_recs,
           '_st_seen': st_seen, '_st_lock': st_lock}
    for k in ('Bmu_a1.0', 'Bnonmu_a1.0', 'Btop1_a1.0', 'Bfull'):
        if k in arms:
            out[k.replace('.', '_') + '_mean'] = float(np.mean(arms[k]))
    return out


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.load(open(MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)

    z = np.load(os.path.join(RES, 'p4176_r2b_readout', 'vectors_v1.npz'))
    t1_frozen = unit(z['NUM_top1'].astype(np.float64).astype(np.float32))

    rng = np.random.default_rng(SEED)
    report = {'phase': 4189, 'model': 'glm', 'smoke': SMOKE,
              'families': {}, 'gates': {}}
    all_rand, full_means = [], []
    for f in ORDER:
        fr = run_family(model, fams, tok, f, rng, t1_frozen)
        if fr.get('aborted'):
            report['families'][f] = fr
            continue
        all_rand.extend(fr['rand_recs'])
        full_means.append(fr['Bfull_mean'])
        st_seen = fr.pop('_st_seen')
        st_lock = fr.pop('_st_lock')
        report['families'][f] = fr
        np.savez_compressed(
            os.path.join(OUT,
                         f'states_{f}_{"smoke" if SMOKE else "main"}.npz'),
            seen_lastcol=st_seen.astype(np.float32),
            lock_lastcol=st_lock.astype(np.float32))

    # ---- gates (alpha=1.0 primary) ---------------------------------------
    def mmean(f, k):
        return report['families'][f][k.replace('.', '_') + '_mean']

    c1 = {f: bool(mmean(f, 'Bmu_a1.0') >= 0.5 * mmean(f, 'Bfull'))
          for f in ANCHOR_FAMS if f in report['families']
          and 'Bmu_a1_0_mean' in report['families'][f]}
    g_c1 = bool(sum(c1.values()) >= 2 and len(c1) == 3)
    c2 = {f: bool(mmean(f, 'Bnonmu_a1.0') <= 0.25 * mmean(f, 'Bfull'))
          for f in ANCHOR_FAMS if f in report['families']
          and 'Bnonmu_a1_0_mean' in report['families'][f]}
    g_c2 = bool(sum(c2.values()) >= 2 and len(c2) == 3)
    num = report['families'].get('NUM', {})
    if 'Btop1_a1_0_mean' in num:
        if (num['Btop1_a1_0_mean'] >= 0.5 * num['Bfull_mean']
                and num['Bmu_a1_0_mean'] < 0.25 * num['Bfull_mean']):
            num_label = 'TOP1'
        elif num['Bmu_a1_0_mean'] >= 0.5 * num['Bfull_mean']:
            num_label = 'MUDIV'
        else:
            num_label = 'DIVERGENT'
    else:
        num_label = 'ABORTED'
    rand_med = float(np.median(all_rand)) if all_rand else 0.0
    full_pooled = float(np.mean(full_means)) if full_means else 0.0
    g_c4 = bool(rand_med / max(full_pooled, 1e-9) <= 0.1)
    g_c5 = bool(full_pooled >= 0.9)
    verdict = (f'CARRY_ANCHOR_{int(g_c5)}_AXIS_'
               f'{"DOMINANT" if g_c1 else "SPLIT"}_NONMU_'
               f'{"INERT" if g_c2 else "ACTIVE"}_NUM_{num_label}_RAND_'
               f'{"CLEAN" if g_c4 else "DIRTY"}')
    report['gates'] = {'c1_per_family': c1, 'c2_per_family': c2,
                       'num_label': num_label,
                       'rand_median': rand_med,
                       'full_pooled_mean': full_pooled,
                       'g_c1': g_c1, 'g_c2': g_c2, 'g_c4': g_c4,
                       'g_c5': g_c5}
    report['verdict'] = verdict
    log(f'GATES: C1={g_c1} C2={g_c2} C4={g_c4} C5={g_c5} NUM={num_label}')
    log(f'VERDICT: {verdict}')

    tag = 'smoke' if SMOKE else 'main'
    with open(os.path.join(OUT, f'report_{tag}.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    log(f'done in {time.time() - t0:.0f}s')
    return report


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    run_selftest()
    run_main()
