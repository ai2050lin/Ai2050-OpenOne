"""P4071 normalization-account direct test (glm4-9b, light GPU).
Does perp@0.4 improvement reproduce under isotropic norm matching
(R_scale: h -> c*h with c = mean ||h_perp||/||h||), or is it
directional? Frozen P4053 pipeline + P4057 deterministic anchors.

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

RES = ROOT / 'tests/glm5/result/p4071_normtest'
SEED = 4071
DOSE = 0.4
A0_ANCHOR = 3.3641598886913724
PERP04_ANCHOR = 0.3304


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_arm(model, prompts, mode, dirv, dose, capture_norm=False):
    """Variant of P53.run_logits_ablate with optional norm capture and
    isotropic scale mode. Returns (logits, norms_before, norms_after)."""
    out, nb_all, na_all = [], [], []
    for st, ids, vb, pos, mask, width in P53._batches(model, prompts):
        r = width - 1 - 1
        assert bool(vb[:, r].all()), f'col {r} not all content'
        xb = P53.forward_blocks(model, ids, pos, mask, width, P53.ABL_L)
        if mode != 'none' and dose > 0:
            ut = torch.from_numpy(np.ascontiguousarray(
                np.asarray(dirv, dtype=np.float32))).to(xb.device)
            h = xb[range(ids.shape[0]), r].float()
            nb = h.norm(dim=1)
            uc = h @ ut
            if mode == 'axis':
                h2 = h - dose * uc[:, None] * ut[None, :]
            elif mode == 'perp':
                h2 = h - dose * (h - uc[:, None] * ut[None, :])
            elif mode == 'scale':
                h2 = dose * h          # dose carries the isotropic c
            else:
                raise ValueError(mode)
            na = h2.norm(dim=1)
            nb_all.append(nb.cpu().numpy())
            na_all.append(na.cpu().numpy())
            xb[range(ids.shape[0]), r] = h2.to(xb.dtype)
        xb = P53.run_blocks_tail(model, xb, ids, pos, mask, width)
        lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
        assert np.isfinite(lg).all(), 'logits not finite'
        out.append(lg)
    nb = np.concatenate(nb_all) if nb_all else None
    na = np.concatenate(na_all) if na_all else None
    return np.concatenate(out, axis=0), nb, na


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H = 64
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    h = rng.standard_normal((8, H)) * (u[None, :] * 3.0 + 0.1)
    ut = torch.from_numpy(np.ascontiguousarray(u.astype(np.float32)))
    ht = torch.from_numpy(np.ascontiguousarray(h.astype(np.float32)))
    # trap1: math identities
    uc = ht @ ut
    h1 = ht - uc[:, None] * ut[None, :]
    assert float((h1 @ ut).abs().max()) < 1e-5, 'trap1 axis@1'
    h2 = ht - DOSE * (ht - uc[:, None] * ut[None, :])
    dp = h2 - (h2 @ ut)[:, None] * ut[None, :]
    do = h - (h @ u)[:, None] * u
    assert np.allclose(dp.numpy(), (1 - DOSE) * do, atol=1e-5), \
        'trap1 perp scale'
    # trap4 logic: scale mode norm = c * orig
    c = 0.83
    hs = c * ht
    assert torch.allclose(hs.norm(dim=1), c * ht.norm(dim=1), atol=1e-6)
    # norm-ratio for perp: ||h2||/||h|| = sqrt(u2 + (1-d)^2 * p2)
    rho = (h2.norm(dim=1) / ht.norm(dim=1)).numpy()
    proj = h @ u
    u2 = proj ** 2 / (h ** 2).sum(axis=1)
    expect = np.sqrt(u2 + (1 - DOSE) ** 2 * (1 - u2))
    assert np.allclose(rho, expect, atol=1e-4), 'trap1 rho identity'
    log('trap1 injection+norm math PASS')
    # trap2: axis anchor
    u34, _ = axes()
    assert abs(np.linalg.norm(u34) - 1) < 1e-8
    log('trap2 axis anchor PASS (norm=1)')
    log('selftest ALL PASS (trap3 = GPU-stage anchor)')


def run_smoke():
    log('smoke begin (glm4-9b, subset entities=6)')
    m20 = json.loads((P53.SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)[:6]
    from kv_bf_glm9 import Engine
    model = Engine()
    u, _ = axes()
    cand = cand_ids_of(model)
    cloze = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    L0, _, _ = run_arm(model, cloze, 'none', u, 0.0)
    mb = P53.cloze_margins(L0, es, e2g, cand)
    log(f'smoke A0 mean={np.mean(mb):.4f}')
    L1, nb, na = run_arm(model, cloze, 'perp', u, DOSE)
    ma = P53.cloze_margins(L1, es, e2g, cand)
    log(f'smoke perp@{DOSE} mean dm='
        f'{np.mean([ma[i] - mb[i] for i in range(len(es))]):.4f} '
        f'rho_med={np.median(na / nb):.4f}')
    model.close()
    assert np.isfinite(mb).all() and np.mean(mb) > 0
    log('smoke OK')


def axes():
    """P4053 frozen axis at ABL_L: returns (u, v_rand)."""
    return P53.load_axis()


def cand_ids_of(model):
    return [model.tok.encode(g, add_special_tokens=False)[0]
            for g in P53.PARENTS]


def run_main():
    log('main begin (glm4-9b, 4 arms)')
    m20 = json.loads((P53.SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    cloze = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    from kv_bf_glm9 import Engine
    model = Engine()
    u, _ = axes()
    cand = cand_ids_of(model)
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    L0, _, _ = run_arm(model, cloze, 'none', u, 0.0)
    mb = P53.cloze_margins(L0, es, e2g, cand)
    a0 = float(np.mean(mb))
    log(f'A0 mean={a0:.4f}')
    assert abs(a0 - A0_ANCHOR) < 1e-6, f'trap3 A0 {a0} vs {A0_ANCHOR}'

    Lp, nb, na = run_arm(model, cloze, 'perp', u, DOSE)
    mp = P53.cloze_margins(Lp, es, e2g, cand)
    dm_perp = np.array([mp[i] - mb[i] for i in range(len(es))])
    d_perp = float(dm_perp.mean())
    rho = na / nb
    log(f'perp@{DOSE} dm={d_perp:.4f} rho_med={np.median(rho):.4f}')
    assert abs(d_perp - PERP04_ANCHOR) < 5e-4, \
        f'trap3 perp@{DOSE} {d_perp} vs {PERP04_ANCHOR}'
    log('trap3 anchors PASS')

    c = float(np.mean(rho))
    Ls, _, _ = run_arm(model, cloze, 'scale', u, c)
    ms = P53.cloze_margins(Ls, es, e2g, cand)
    dm_scale = float(np.mean([ms[i] - mb[i] for i in range(len(es))]))
    log(f'R_scale c={c:.4f} dm={dm_scale:.4f}')

    La, _, _ = run_arm(model, cloze, 'axis', u, DOSE)
    ma = P53.cloze_margins(La, es, e2g, cand)
    dm_axis = float(np.mean([ma[i] - mb[i] for i in range(len(es))]))
    log(f'axis@{DOSE} dm={dm_axis:.4f} elapsed={time.time() - t0:.0f}s')
    model.close()

    # per-prompt dm for the perp arm (mean over 7 parents per entity)
    dm_ent = dm_perp
    from scipy.stats import spearmanr
    rho_ent = np.array([rho[i * 7:(i + 1) * 7].mean()
                        for i in range(len(es))])
    sp, sp_p = spearmanr(dm_ent, rho_ent)

    res = {'meta': {'phase': 4071, 'model': 'glm4-9b', 'dose': DOSE,
                    'n_prompts': len(cloze)},
           'a0_margin_mean': a0,
           'dm': {'perp@0.4': round(d_perp, 4),
                  'R_scale': round(dm_scale, 4),
                  'axis@0.4': round(dm_axis, 4)},
           'c_isotropic': round(c, 4),
           'spearman_dm_rho': {'rho_s': round(float(sp), 3),
                               'p': round(float(sp_p), 5)}}
    g_n1 = bool(dm_scale >= 0.5 * d_perp and dm_scale >= 0.10)
    g_n2 = bool(d_perp >= 0.15 and dm_scale < 0.10)
    res['gates'] = {'G-N1_norm_confirmed': g_n1,
                    'G-N2_directional_confirmed': g_n2,
                    'G-N3_corr_abs_ge_0.3': bool(abs(sp) >= 0.3)}
    if g_n1:
        verdict = 'NORM_ACCOUNT_CONFIRMED'
    elif g_n2:
        verdict = 'DIRECTIONAL_ACCOUNT_CONFIRMED'
    else:
        verdict = 'PARTIAL_ACCOUNTS'
    res['verdict'] = verdict
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f'verdict={verdict}')
    log('main done')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    {'selftest': run_selftest, 'smoke': run_smoke,
     'main': run_main}[a.stage]()
