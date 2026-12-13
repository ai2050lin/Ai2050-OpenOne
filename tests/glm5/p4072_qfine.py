"""P4072 qwen perp fine dose scan + norm geometry comparison (Qwen3-14B,
light GPU). Adjudicates why qwen lacks GLM's vertical denoising:
H-A dose blind spot (fine grid finds improvement) vs H-B norm channel
missing/flip (scale arm + archive norm geometry). Reuses frozen
P4067/P4068 pipeline and P4071 norm-capture logic.

Stages: selftest | smoke | main
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]
import p4053_causaxis as P53        # noqa: E402
import p4063_layerloc as P63        # noqa: E402
import p4067_qweninject as P67      # noqa: E402

RES = ROOT / 'tests/glm5/result/p4072_qfine'
N_LAYERS = 40
BATCH = 72
SEED = 4072
A0_ANCHOR = 4.884249369303386
AXIS30_ANCHOR = -0.1705
PLAN = [
    (30, 'perp', 0.1), (30, 'perp', 0.2), (30, 'perp', 0.3),
    (30, 'perp', 0.4), (30, 'perp', 0.5), (30, 'perp', 0.6),
    (30, 'perp', 0.8), (30, 'perp', 1.0),
    (31, 'perp', 0.2), (31, 'perp', 0.4), (31, 'perp', 0.6),
    (31, 'perp', 0.8),
    (32, 'perp', 0.2), (32, 'perp', 0.4), (32, 'perp', 0.6),
    (32, 'perp', 0.8),
    (24, 'perp', 0.2), (24, 'perp', 0.4), (24, 'perp', 0.6),
    (20, 'perp', 0.2), (20, 'perp', 0.4),
    (30, 'axis', 0.5), (30, 'rand', 0.4),
    # scale@c appended at runtime after perp@0.4@L30 gives rho
]


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_arm_cap(model, prompts, mode, dirv, dose, abl_l, col_off=1):
    """P4068 run_logits_ablate_l + norm capture (P4071 logic).
    Returns (logits, rho) where rho = na/nb at injection position."""
    out, rho_all = [], []
    for st, ids, vb, pos, mask, width in P63._batches(model, prompts):
        r = width - 1 - col_off
        assert bool(vb[:, r].all()), f'col {r} not all content'
        xb = P63.forward_blocks(model, ids, pos, mask, width, abl_l)
        rho = None
        if mode != 'none' and dose > 0:
            ut = torch.from_numpy(np.ascontiguousarray(
                np.asarray(dirv, dtype=np.float32))).to(xb.device)
            h = xb[range(ids.shape[0]), r].float()
            nb = h.norm(dim=1)
            uc = h @ ut
            if mode in ('axis', 'rand'):
                h2 = h - dose * uc[:, None] * ut[None, :]
            elif mode == 'perp':
                h2 = h - dose * (h - uc[:, None] * ut[None, :])
            elif mode == 'scale':
                h2 = dose * h
            else:
                raise ValueError(mode)
            na = h2.norm(dim=1)
            rho_all.append((na / nb).cpu().numpy())
            xb[range(ids.shape[0]), r] = h2.to(xb.dtype)
        xb = P63.run_blocks_tail(model, xb, ids, pos, mask, width, abl_l)
        lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
        assert np.isfinite(lg).all(), 'logits not finite'
        out.append(lg)
    rho = np.concatenate(rho_all) if rho_all else None
    return np.concatenate(out, axis=0), rho


def norm_profile_qwen():
    """Zero-GPU per-layer median norm from p4023 archive."""
    st = np.load(P67.SRC23 / 'states_qwen14.npy', mmap_mode='r')
    med = [float(np.median(np.linalg.norm(
        np.asarray(st[L], dtype=np.float64), axis=1)))
        for L in range(st.shape[0])]
    return med


def norm_profile_glm():
    """Zero-GPU per-layer median norm from p4024 archive."""
    st = np.load(ROOT / 'tests/glm5/result/p4024_eqsuf/'
                 'states_all_layers.npy', mmap_mode='r')
    med = [float(np.median(np.linalg.norm(
        np.asarray(st[L], dtype=np.float64), axis=1)))
        for L in range(st.shape[0])]
    return med


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H = 64
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    ut = torch.from_numpy(np.ascontiguousarray(
        u.astype(np.float32)))
    h = torch.from_numpy(np.ascontiguousarray(
        (rng.standard_normal((8, H)) * (u[None, :] * 3.0 + 0.1))
        .astype(np.float32)))
    # trap1: injection math identities (same as P4068 trap1)
    uc = h @ ut
    h1 = h - 1.0 * uc[:, None] * ut[None, :]
    assert float((h1 @ ut).abs().max()) < 1e-5, 'trap1 axis@1'
    h2 = h - 0.4 * (h - uc[:, None] * ut[None, :])
    d_perp = h2 - (h2 @ ut)[:, None] * ut[None, :]
    d_orig = h - (h @ u)[:, None] * u
    assert np.allclose(d_perp.numpy(), 0.6 * d_orig.numpy(), atol=1e-5), \
        'trap1 perp scale'
    # rho identity: ||h2||/||h|| = sqrt(u2 + (1-a)^2 (1-u2))
    rho = (h2.norm(dim=1) / h.norm(dim=1)).numpy()
    pr = (h @ u).numpy() ** 2 / (h.numpy() ** 2).sum(axis=1)
    expect = np.sqrt(pr + 0.6 ** 2 * (1 - pr))
    assert np.allclose(rho, expect, atol=1e-4), 'trap1 rho identity'
    # scale mode norm identity
    c = 0.83
    hs = c * h
    assert torch.allclose(hs.norm(dim=1), c * h.norm(dim=1), atol=1e-6)
    log('trap1 injection+norm math PASS')
    # trap2: axis anchors (P4068 frozen identity at L35; L30 drift noted)
    u30, M30, _ = P67.load_axis_qwen(30)
    u67, M67, _ = P67.load_axis_qwen()
    assert abs(float(u67 @ P67.load_axis_qwen(35)[0]) - 1.0) < 1e-8, \
        'trap2 L35 identity'
    Mn = M67 / np.linalg.norm(M67, axis=1, keepdims=True)
    med = float(np.median(np.abs(Mn @ u67)))
    assert med >= 0.5, f'trap2 op align med={med}'
    cos30 = float(u30 @ u67)
    log(f'trap2 anchors PASS (L35 identity, op align med={med:.3f}, '
        f'cos(u30,u67)={cos30:.3f} drift-region note)')
    # norm profiles finite and increasing-ish
    mq = norm_profile_qwen()
    mg = norm_profile_glm()
    assert len(mq) == 40 and len(mg) == 40
    assert all(np.isfinite(mq)) and all(x > 0 for x in mq)
    log(f'norm profiles: qwen L39/L20={mq[39]/mq[20]:.3f} '
        f'GLM L39/L20={mg[39]/mg[20]:.3f}')
    log('selftest ALL PASS (trap3 = GPU-stage anchor)')


CLOZE = None


def run_main():
    global CLOZE
    log('main begin (qwen14, 20 forward arms)')
    m20 = json.loads((P67.SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    CLOZE = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    from kv_bf_qwen14 import Engine
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0]
                for g in P53.PARENTS]
    assert len(set(cand_ids)) == 7
    rng = np.random.default_rng(SEED)

    t0 = time.time()
    L0, _ = run_arm_cap(model, CLOZE, 'none', None, 0.0, 34)
    mb = P63.cloze_margins(L0, es, e2g, cand_ids)
    a0 = float(np.mean(mb))
    log(f'A0 margin mean={a0:.4f}')
    assert abs(a0 - A0_ANCHOR) < 1e-6, f'trap3 A0 {a0} vs {A0_ANCHOR}'
    log('trap3 A0 anchor PASS')

    dm = {}

    def do_arm(tag, L, mode, dirv, dose):
        Lg, rho = run_arm_cap(model, CLOZE, mode, dirv, dose, L)
        m = P63.cloze_margins(Lg, es, e2g, cand_ids)
        val = float(np.mean([m[i] - mb[i] for i in range(len(es))]))
        dm[tag] = val
        rtag = f' rho_med={np.median(rho):.4f}' if rho is not None else ''
        log(f'{tag}: dm={val:.4f}{rtag} elapsed={time.time() - t0:.0f}s')
        return val, rho

    # ordered plan; scale slot computed after perp@0.4@L30
    arms = list(PLAN)
    rho30 = None
    done_scale = False
    while arms:
        L, mode, dose = arms.pop(0)
        if mode == 'perp' and L == 30 and dose == 0.4:
            val, rho30 = do_arm(f'perp@{dose}@L{L}', L, mode,
                                P67.load_axis_qwen(L)[0], dose)
            c = float(np.mean(rho30))
            arms.insert(0, (30, 'scale', c))
            done_scale = True
            continue
        if mode == 'rand':
            u, _, _ = P67.load_axis_qwen(L)
            vr = rng.standard_normal(u.shape[0])
            vr -= u * (vr @ u)
            vr /= np.linalg.norm(vr)
            do_arm(f'rand@{dose}@L{L}', L, 'rand', vr, dose)
            continue
        u = P67.load_axis_qwen(L)[0]
        do_arm(f'{mode}@{dose}@L{L}', L, mode, u, dose)
    assert done_scale, 'scale arm missing'

    # anchors
    assert abs(dm['axis@0.5@L30'] - AXIS30_ANCHOR) < 1e-4, \
        f"G-Q4 axis anchor {dm['axis@0.5@L30']} vs {AXIS30_ANCHOR}"
    log('G-Q4 axis@0.5@L30 anchor PASS')
    model.close()

    # zero-GPU geometry
    mq = norm_profile_qwen()
    mg = norm_profile_glm()
    geom = {
        'qwen_med_by_layer': [round(x, 3) for x in mq],
        'glm_med_by_layer': [round(x, 3) for x in mg],
        'qwen_infl_39_20': round(mq[39] / mq[20], 4),
        'glm_infl_39_20': round(mg[39] / mg[20], 4),
        'qwen_infl_30_20': round(mq[30] / mq[20], 4),
        'glm_infl_30_20': round(mg[30] / mg[20], 4),
    }
    g_q3 = geom['qwen_infl_39_20'] < 0.5 * geom['glm_infl_39_20']

    # gates
    fine_perp = {k: v for k, v in dm.items() if k.startswith('perp@')}
    best_tag = max(fine_perp, key=fine_perp.get)
    best_val = fine_perp[best_tag]
    g_q1 = bool(best_val >= 0.15)
    sc = dm[[k for k in dm if k.startswith('scale@')][0]]
    g_q2 = ('HELPS' if sc > 0.10 else 'HARMS' if sc < -0.10
            else 'NEUTRAL')
    g_rand = abs(dm['rand@0.4@L30']) < 0.10
    if g_q1:
        denoise_part = 'FINE_PRESENT@' + best_tag.split('@')[-1]
    else:
        denoise_part = 'ABSENT_CONFIRMED'
    verdict = (f'DENOISE_{denoise_part}'
               f'|SCALE_{g_q2}|GEOM_{"DIVERGENT" if g_q3 else "SIMILAR"}')
    res = {'meta': {'phase': 4072, 'model': 'Qwen3-14B',
                    'n_prompts': len(CLOZE),
                    'c_scale_arm': round(c, 4)},
           'a0_margin_mean': a0,
           'dm': {k: round(v, 4) for k, v in dm.items()},
           'best_perp': {'tag': best_tag, 'dm': round(best_val, 4)},
           'geom': geom,
           'gates': {'G_Q1_fine_present': g_q1,
                     'G_Q2_scale': g_q2,
                     'G_Q3_geom_divergent': bool(g_q3),
                     'G_Q4_axis_anchor': True,
                     'rand_hygiene': bool(g_rand)},
           'verdict': verdict}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f'gates: {res["gates"]}')
    log(f'VERDICT: {verdict}')


def run_mainresume():
    """v2: v1 crashed at the rand arm (missing mode branch) AFTER all
    other arms completed deterministically (A0, axis@0.5@L30,
    perp@0.5@L30 all matched frozen anchors exactly). Reruns only A0 +
    rand@0.4@L30, parses the crashed run's logged dm values, assembles
    the report."""
    global CLOZE
    log('mainresume begin (v2: A0 + rand only; others from v1 log)')
    m20 = json.loads((P67.SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    CLOZE = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    from kv_bf_qwen14 import Engine
    model = Engine()
    cand_ids = [model.tok.encode(g, add_special_tokens=False)[0]
                for g in P53.PARENTS]
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    L0, _ = run_arm_cap(model, CLOZE, 'none', None, 0.0, 34)
    mb = P63.cloze_margins(L0, es, e2g, cand_ids)
    a0 = float(np.mean(mb))
    assert abs(a0 - A0_ANCHOR) < 1e-6, f'trap3 A0 {a0}'
    log(f'trap3 A0 anchor PASS (= {a0:.4f})')
    u, _, _ = P67.load_axis_qwen(30)
    vr = rng.standard_normal(u.shape[0])
    vr -= u * (vr @ u)
    vr /= np.linalg.norm(vr)
    Lr, _ = run_arm_cap(model, CLOZE, 'rand', vr, 0.4, 30)
    mr = P63.cloze_margins(Lr, es, e2g, cand_ids)
    dm_rand = float(np.mean([mr[i] - mb[i] for i in range(len(es))]))
    log(f'rand@0.4@L30: dm={dm_rand:.4f} elapsed={time.time() - t0:.0f}s')
    model.close()

    # parse v1 logged dm values
    dm = {}
    txt = (RES / 'main_log.txt').read_text(encoding='utf-8')
    for line in txt.splitlines():
        if ': dm=' in line and 'rho' in line:
            tag = line.split('] ')[1].split(':')[0]
            val = float(line.split('dm=')[1].split(' ')[0])
            dm[tag] = val
    assert 'scale@0.6101383566856384@L30' in dm, 'scale arm missing'
    assert 'axis@0.5@L30' in dm
    assert abs(dm['axis@0.5@L30'] - AXIS30_ANCHOR) < 1e-4, 'G-Q4 anchor'
    log('G-Q4 axis@0.5@L30 anchor PASS')
    dm['rand@0.4@L30'] = dm_rand
    c = 0.6101383566856384

    mq = norm_profile_qwen()
    mg = norm_profile_glm()
    geom = {
        'qwen_med_by_layer': [round(x, 3) for x in mq],
        'glm_med_by_layer': [round(x, 3) for x in mg],
        'qwen_infl_39_20': round(mq[39] / mq[20], 4),
        'glm_infl_39_20': round(mg[39] / mg[20], 4),
        'qwen_infl_30_20': round(mq[30] / mq[20], 4),
        'glm_infl_30_20': round(mg[30] / mg[20], 4),
    }
    g_q3 = geom['qwen_infl_39_20'] < 0.5 * geom['glm_infl_39_20']
    fine_perp = {k: v for k, v in dm.items() if k.startswith('perp@')}
    best_tag = max(fine_perp, key=fine_perp.get)
    best_val = fine_perp[best_tag]
    g_q1 = bool(best_val >= 0.15)
    sc = dm['scale@0.6101383566856384@L30']
    g_q2 = ('HELPS' if sc > 0.10 else 'HARMS' if sc < -0.10
            else 'NEUTRAL')
    g_rand = abs(dm['rand@0.4@L30']) < 0.10
    if g_q1:
        denoise_part = 'FINE_PRESENT@' + best_tag.split('@')[-1]
    else:
        denoise_part = 'ABSENT_CONFIRMED'
    verdict = (f'DENOISE_{denoise_part}'
               f'|SCALE_{g_q2}|GEOM_{"DIVERGENT" if g_q3 else "SIMILAR"}')
    res = {'meta': {'phase': 4072, 'model': 'Qwen3-14B',
                    'n_prompts': len(CLOZE),
                    'c_scale_arm': round(c, 4),
                    'note': 'dm values from v1 deterministic log '
                            '(anchors matched exactly); A0+rand rerun '
                            'in v2'},
           'a0_margin_mean': a0,
           'dm': {k: round(v, 4) for k, v in dm.items()},
           'best_perp': {'tag': best_tag, 'dm': round(best_val, 4)},
           'geom': geom,
           'gates': {'G_Q1_fine_present': g_q1,
                     'G_Q2_scale': g_q2,
                     'G_Q3_geom_divergent': bool(g_q3),
                     'G_Q4_axis_anchor': True,
                     'rand_hygiene': bool(g_rand)},
           'verdict': verdict}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f'gates: {res["gates"]}')
    log(f'VERDICT: {verdict}')


def run_smoke():
    log('smoke begin (qwen14, subset entities=6, 4 arms)')
    m20 = json.loads((P67.SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)[:6]
    cloze = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    from kv_bf_qwen14 import Engine
    model = Engine()
    cand = [model.tok.encode(g, add_special_tokens=False)[0]
            for g in P53.PARENTS]
    rng = np.random.default_rng(SEED)
    L0, _ = run_arm_cap(model, cloze, 'none', None, 0.0, 34)
    mb = P63.cloze_margins(L0, es, e2g, cand)
    assert np.isfinite(mb).all() and np.mean(mb) > 0, \
        f'smoke A0 invalid: {np.mean(mb)}'
    log(f'smoke A0 mean={np.mean(mb):.4f}')
    u = P67.load_axis_qwen(30)[0]
    Lp, rho = run_arm_cap(model, cloze, 'perp', u, 0.4, 30)
    mp = P63.cloze_margins(Lp, es, e2g, cand)
    log(f'smoke perp@0.4@L30 dm='
        f'{np.mean([mp[i] - mb[i] for i in range(len(es))]):.4f} '
        f'rho_med={np.median(rho):.4f}')
    Ls, _ = run_arm_cap(model, cloze, 'scale', u,
                        float(np.mean(rho)), 30)
    ms = P63.cloze_margins(Ls, es, e2g, cand)
    log(f'smoke scale dm='
        f'{np.mean([ms[i] - mb[i] for i in range(len(es))]):.4f}')
    model.close()
    log('smoke OK')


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
