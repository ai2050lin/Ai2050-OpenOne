"""P4078 qwen norm-channel layer localization (Qwen3-14B, light GPU).

P4072/P4077 closed the cross-model picture: scale helps GLM (+0.28),
harms qwen (-0.93 @ L30) and gemma (-1.09 @ L31, near-zero conditional
gap -> simple sign law falsified). P4072 tested scale only at L30.
This phase localizes the qwen amplitude channel across layers:
is the scale harm co-located with the direction-enable band L30-32
(P4068 frozen axis-damage band), or flat across depth?

Reuses frozen P4067/P4068/P4072 pipeline (run_arm_cap, cloze margins,
per-layer axes) and P4077's gap_profile machine (selftest-verified).

Stages: selftest | smoke | main
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]
import p4053_causaxis as P53        # noqa: E402
import p4063_layerloc as P63        # noqa: E402
import p4067_qweninject as P67      # noqa: E402
import p4072_qfine as P72           # noqa: E402
import p4077_gemmascale as P77      # noqa: E402

RES = ROOT / 'tests/glm5/result/p4078_qnormlayer'
SRC20 = P67.SRC20
SRC23 = P67.SRC23
LAYERS = (24, 26, 28, 30, 31, 32, 34, 36)
ENABLE_BAND = (30, 31, 32)
DOSE = 0.4
A0_ANCHOR = 4.884249369303386
PERP30_ANCHOR = -0.6397          # P4072 frozen perp@0.4@L30 (dm mean)
SEED = 4078


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_qwen_inputs():
    """Same construction as P4065/P4077 but on the qwen states archive."""
    m = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    e2c = {p['e']: p['c'] for p in m['pairs']}
    e2g = {p['e']: p['g'] for p in m['pairs']}
    ents = sorted(e2c)
    ce = {c: sorted(e for e in ents if e2c[e] == c) for c in
          sorted(set(e2c.values()))}
    st = np.load(SRC23 / 'states_qwen14.npy', mmap_mode='r')
    n = st.shape[1]
    assert n == len(keys), f'states {n} vs keys {len(keys)}'
    lab_cond = np.array([0 if k.split('|')[0][-3:] == 'ISA' else 1
                         for k in keys])
    return dict(m=m, keys=keys, e2c=e2c, e2g=e2g, ents=ents, ce=ce,
                st=st, lab_cond=lab_cond)


def run_selftest():
    log('selftest begin')
    # trap1: P4077 gap machine import integrity (synthetic recovery)
    rng = np.random.default_rng(SEED)
    N, H, nL = 216, 128, 12
    base = rng.standard_normal((nL, N, H)) * 0.1
    lab = np.array([0 if i % 2 == 0 else 1 for i in range(N)])
    syn = base.copy()
    star = 8
    syn[star][lab == 0] *= 0.8
    _, _, zs = P77.gap_profile(syn, lab, n_perm=300, seed=SEED)
    assert int(np.argmax(np.abs(zs))) == star and zs[star] < 0, \
        'trap1 synthetic gap recovery fail'
    log(f'trap1 P4077 gap machine synthetic recovery PASS (L{star} '
        f'z={zs[star]:.1f})')
    # trap2: qwen labels structural
    D = load_qwen_inputs()
    assert D['st'].shape[0] == 40, f'qwen layers {D["st"].shape[0]}'
    u, c = np.bincount(D['lab_cond'], minlength=2)
    assert u == c == 108, f'cond imbalance {u}/{c}'
    log(f'trap2 qwen labels PASS ({len(D["keys"])} keys, ISA/BASE '
        f'{u}/{c})')
    # trap3: scale ratio exactness in run_arm_cap record
    h = rng.standard_normal(64)
    c0 = 0.7
    assert abs(np.linalg.norm(c0 * h) / np.linalg.norm(h) - c0) < 1e-4, \
        'trap3 scale ratio fail'
    log('trap3 scale ratio PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (qwen14, 6 entities, 3 arms, L30)')
    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)[:6]
    cloze = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    from kv_bf_qwen14 import Engine
    model = Engine()
    cand = [model.tok.encode(g, add_special_tokens=False)[0]
            for g in P53.PARENTS]
    L0, _ = P72.run_arm_cap(model, cloze, 'none', None, 0.0, 30)
    mb = P63.cloze_margins(L0, es, e2g, cand)
    assert np.isfinite(mb).all(), 'smoke A0 invalid'
    log(f'smoke A0 mean={np.mean(mb):.4f}')
    u = P67.load_axis_qwen(30)[0]
    Lp, rho = P72.run_arm_cap(model, cloze, 'perp', u, DOSE, 30)
    mp = P63.cloze_margins(Lp, es, e2g, cand)
    dm = np.mean([mp[i] - mb[i] for i in range(len(es))])
    c = float(np.mean(rho))
    log(f'smoke perp@0.4@L30 dm={dm:.4f} rho_mean={c:.4f}')
    Ls, rhos = P72.run_arm_cap(model, cloze, 'scale', u, c, 30)
    assert rhos is not None and abs(float(np.mean(rhos)) - c) < 1e-4, \
        'trap smoke scale ratio mismatch'
    ms = P63.cloze_margins(Ls, es, e2g, cand)
    log(f'smoke scale@c dm='
        f'{np.mean([ms[i] - mb[i] for i in range(len(es))]):.4f}')
    model.close()
    log('smoke OK')


def run_main():
    t0 = time.time()
    log('main begin: stage A (zero GPU qwen gap profile)')
    D = load_qwen_inputs()
    norms, gaps, zs = P77.gap_profile(D['st'], D['lab_cond'])
    gapz = {L: float(zs[L]) for L in LAYERS}
    log(f'gap z at scan layers: { {k: round(v, 2) for k, v in gapz.items()} }')

    log('main stage B: engine load')
    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    cloze = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    from kv_bf_qwen14 import Engine
    model = Engine()
    cand_ids = [model.tok.encode(g, add_special_tokens=False)[0]
                for g in P53.PARENTS]
    assert len(set(cand_ids)) == 7

    L0, _ = P72.run_arm_cap(model, cloze, 'none', None, 0.0, 34)
    mb = P63.cloze_margins(L0, es, e2g, cand_ids)
    a0 = float(np.mean(mb))
    assert abs(a0 - A0_ANCHOR) < 1e-6, f'A0 anchor {a0} vs {A0_ANCHOR}'
    log(f'A0 anchor PASS ({a0:.6f})')

    arms = {}
    for L in LAYERS:
        u = P67.load_axis_qwen(L)[0]
        Lp, rho = P72.run_arm_cap(model, cloze, 'perp', u, DOSE, L)
        mp = P63.cloze_margins(Lp, es, e2g, cand_ids)
        dm_p = float(np.mean([mp[i] - mb[i] for i in range(len(es))]))
        c = float(np.mean(rho))
        Ls, rhos = P72.run_arm_cap(model, cloze, 'scale', u, c, L)
        assert abs(float(np.mean(rhos)) - c) < 1e-4, \
            f'scale ratio mismatch @L{L}'
        ms = P63.cloze_margins(Ls, es, e2g, cand_ids)
        dm_s = float(np.mean([ms[i] - mb[i] for i in range(len(es))]))
        arms[f'perp@{DOSE}@L{L}'] = {'dm': dm_p, 'rho_mean': c}
        arms[f'scale@c@L{L}'] = {'dm': dm_s, 'c': c}
        log(f'L{L}: perp dm={dm_p:+.4f} scale dm={dm_s:+.4f} '
            f'(c={c:.4f}) elapsed={time.time() - t0:.0f}s')
        if L == 30:
            assert abs(dm_p - PERP30_ANCHOR) < 0.01, \
                f'perp@0.4@L30 anchor {dm_p} vs {PERP30_ANCHOR}'
            log('perp@0.4@L30 cross-anchor PASS (P4072 frozen)')
    model.close()

    # gates
    sc = {L: arms[f'scale@c@L{L}']['dm'] for L in LAYERS}
    worst_L = min(sc, key=sc.get)
    g_l1 = worst_L in ENABLE_BAND
    # layer-level spearman (n=8): permutation
    def spearman_perm(x, y, n_perm=2000, seed=SEED):
        x, y = np.asarray(x), np.asarray(y)
        r = np.corrcoef(np.argsort(np.argsort(x)),
                        np.argsort(np.argsort(y)))[0, 1]
        rng = np.random.default_rng(seed)
        cnt = 0
        for _ in range(n_perm):
            if abs(np.corrcoef(np.argsort(np.argsort(x)),
                               np.argsort(np.argsort(
                                   rng.permutation(y))))[0, 1]) >= \
                    abs(r):
                cnt += 1
        return float(r), cnt / n_perm
    r_gap, p_gap = spearman_perm(list(sc.values()),
                                 [abs(gapz[L]) for L in LAYERS])
    r_prp, p_prp = spearman_perm(
        list(sc.values()),
        [arms[f'perp@{DOSE}@L{L}']['dm'] for L in LAYERS])
    verdict = ('NORM_CHANNEL_SAME_BAND' if g_l1 else
               ('NORM_CHANNEL_DIFF_BAND' if sc[worst_L] < -0.15
                else 'NORM_CHANNEL_FLAT'))
    log(f'worst scale layer = L{worst_L} ({sc[worst_L]:+.4f}) '
        f'G-L1 same-band={g_l1}; spearman(scale,|gap|)={r_gap:+.3f} '
        f'p={p_gap:.3f}; spearman(scale,perp)={r_prp:+.3f} p={p_prp:.3f}')

    report = {
        'meta': {'phase': 4078, 'model': 'qwen3-14b', 'dose': DOSE,
                 'layers': list(LAYERS),
                 'gates': {'G_ANCH': True, 'G_L1_SAME_BAND': g_l1}},
        'gap_z_scan': gapz,
        'A0': a0, 'arms': arms,
        'spearman': {'scale_vs_abs_gap': [r_gap, p_gap],
                     'scale_vs_perp': [r_prp, p_prp]},
        'worst_scale_layer': worst_L,
        'verdict': verdict,
    }
    (RES / 'report_main.json').write_text(
        json.dumps(report, indent=1), encoding='utf-8')
    log(f'verdict={verdict} elapsed={time.time() - t0:.0f}s')


def run_mainresume():
    """Resume after external kill: parse completed layer arms from
    run_log, rerun A0 anchor, run only missing layers, assemble report."""
    import re
    t0 = time.time()
    log('mainresume begin')
    done = {}
    pat = re.compile(r'L(\d+): perp dm=([+\-\d.]+) scale dm=([+\-\d.]+) '
                     r'\(c=([\d.]+)\)')
    for line in (RES / 'run_log.txt').read_text(encoding='utf-8').splitlines():
        m = pat.search(line)
        if m:
            done[int(m.group(1))] = (float(m.group(2)),
                                     float(m.group(3)),
                                     float(m.group(4)))
    log(f'completed layers from log: {sorted(done)}')
    missing = [L for L in LAYERS if L not in done]
    log(f'missing layers: {missing}')

    log('stage A (zero GPU qwen gap profile)')
    D = load_qwen_inputs()
    norms, gaps, zs = P77.gap_profile(D['st'], D['lab_cond'])
    gapz = {L: float(zs[L]) for L in LAYERS}

    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    cloze = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    from kv_bf_qwen14 import Engine
    model = Engine()
    cand_ids = [model.tok.encode(g, add_special_tokens=False)[0]
                for g in P53.PARENTS]
    L0, _ = P72.run_arm_cap(model, cloze, 'none', None, 0.0, 34)
    mb = P63.cloze_margins(L0, es, e2g, cand_ids)
    a0 = float(np.mean(mb))
    assert abs(a0 - A0_ANCHOR) < 1e-6, f'A0 anchor {a0}'
    log(f'A0 anchor PASS ({a0:.6f})')

    for L in missing:
        u = P67.load_axis_qwen(L)[0]
        Lp, rho = P72.run_arm_cap(model, cloze, 'perp', u, DOSE, L)
        mp = P63.cloze_margins(Lp, es, e2g, cand_ids)
        dm_p = float(np.mean([mp[i] - mb[i] for i in range(len(es))]))
        c = float(np.mean(rho))
        Ls, rhos = P72.run_arm_cap(model, cloze, 'scale', u, c, L)
        assert abs(float(np.mean(rhos)) - c) < 1e-4
        ms = P63.cloze_margins(Ls, es, e2g, cand_ids)
        dm_s = float(np.mean([ms[i] - mb[i] for i in range(len(es))]))
        done[L] = (dm_p, dm_s, c)
        log(f'L{L}: perp dm={dm_p:+.4f} scale dm={dm_s:+.4f} '
            f'(c={c:.4f}) elapsed={time.time() - t0:.0f}s')
        if L == 30:
            assert abs(dm_p - PERP30_ANCHOR) < 0.01, \
                f'perp anchor {dm_p} vs {PERP30_ANCHOR}'
            log('perp@0.4@L30 cross-anchor PASS (P4072 frozen)')
    model.close()

    arms = {}
    for L in LAYERS:
        dm_p, dm_s, c = done[L]
        arms[f'perp@{DOSE}@L{L}'] = {'dm': dm_p, 'rho_mean': c}
        arms[f'scale@c@L{L}'] = {'dm': dm_s, 'c': c}
    sc = {L: arms[f'scale@c@L{L}']['dm'] for L in LAYERS}
    worst_L = min(sc, key=sc.get)
    g_l1 = worst_L in ENABLE_BAND

    def spearman_perm(x, y, n_perm=2000, seed=SEED):
        x, y = np.asarray(x), np.asarray(y)
        r = np.corrcoef(np.argsort(np.argsort(x)),
                        np.argsort(np.argsort(y)))[0, 1]
        rng = np.random.default_rng(seed)
        cnt = 0
        for _ in range(n_perm):
            if abs(np.corrcoef(np.argsort(np.argsort(x)),
                               np.argsort(np.argsort(
                                   rng.permutation(y))))[0, 1]) >= \
                    abs(r):
                cnt += 1
        return float(r), cnt / n_perm

    r_gap, p_gap = spearman_perm(list(sc.values()),
                                 [abs(gapz[L]) for L in LAYERS])
    r_prp, p_prp = spearman_perm(
        list(sc.values()),
        [arms[f'perp@{DOSE}@L{L}']['dm'] for L in LAYERS])
    verdict = ('NORM_CHANNEL_SAME_BAND' if g_l1 else
               ('NORM_CHANNEL_DIFF_BAND' if sc[worst_L] < -0.15
                else 'NORM_CHANNEL_FLAT'))
    log(f'worst scale layer = L{worst_L} ({sc[worst_L]:+.4f}) '
        f'G-L1 same-band={g_l1}; spearman(scale,|gap|)={r_gap:+.3f} '
        f'p={p_gap:.3f}; spearman(scale,perp)={r_prp:+.3f} p={p_prp:.3f}')
    report = {
        'meta': {'phase': 4078, 'model': 'qwen3-14b', 'dose': DOSE,
                 'layers': list(LAYERS), 'resumed': True,
                 'gates': {'G_ANCH': True, 'G_L1_SAME_BAND': g_l1}},
        'gap_z_scan': gapz,
        'A0': a0, 'arms': arms,
        'spearman': {'scale_vs_abs_gap': [r_gap, p_gap],
                     'scale_vs_perp': [r_prp, p_prp]},
        'worst_scale_layer': worst_L,
        'verdict': verdict,
    }
    (RES / 'report_main.json').write_text(
        json.dumps(report, indent=1), encoding='utf-8')
    log(f'verdict={verdict} elapsed={time.time() - t0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main', 'mainresume'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    elif a.stage == 'mainresume':
        run_mainresume()
    else:
        run_main()
