"""P4076 per-sentence norm matching arm (glm4-9b, light GPU).
Strongest form of the P4071 norm account: scale each sentence by its
OWN perp@0.4-induced norm ratio (per-sentence c_i) instead of the
constant c. Anchors = P4071 frozen values.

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

RES = ROOT / 'tests/glm5/result/p4076_persnorm'
SEED = 4076
DOSE = 0.4
A0_ANCHOR = 3.3641598886913724
PERP04_ANCHOR = 0.3304
CONST_C = 0.6329
CONST_ANCHOR = 0.2849


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_arm(model, prompts, mode, dirv, dose):
    """P4071 run_arm extended: dose may be a per-sentence vector for
    mode='scale_ps' (batch order deterministic). Returns (logits, rho)."""
    out, rho_all = [], []
    for st, ids, vb, pos, mask, width in P53._batches(model, prompts):
        r = width - 1 - 1
        assert bool(vb[:, r].all()), f'col {r} not all content'
        xb = P53.forward_blocks(model, ids, pos, mask, width, P53.ABL_L)
        rho = None
        if mode != 'none' and dose is not None:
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
                h2 = dose * h
            elif mode == 'scale_ps':
                c = np.asarray(dose, dtype=np.float32)[st:st + ids.shape[0]]
                assert len(c) == ids.shape[0]
                c = torch.from_numpy(np.ascontiguousarray(c)).to(
                    xb.device)
                h2 = c[:, None] * h
            else:
                raise ValueError(mode)
            na = h2.norm(dim=1)
            rho_all.append((na / nb).cpu().numpy())
            xb[range(ids.shape[0]), r] = h2.to(xb.dtype)
        xb = P53.run_blocks_tail(model, xb, ids, pos, mask, width)
        lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
        assert np.isfinite(lg).all(), 'logits not finite'
        out.append(lg)
    rho = np.concatenate(rho_all) if rho_all else None
    return np.concatenate(out, axis=0), rho


def cand_ids_of(model):
    return [model.tok.encode(g, add_special_tokens=False)[0]
            for g in P53.PARENTS]


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H = 64
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    h = torch.from_numpy(np.ascontiguousarray(
        (rng.standard_normal((8, H)) * (u[None, :] * 3.0 + 0.1))
        .astype(np.float32)))
    ut = torch.from_numpy(np.ascontiguousarray(u.astype(np.float32)))
    # trap1: per-sentence scale identities
    c = torch.tensor([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
    h2 = c[:, None] * h
    assert torch.allclose(h2.norm(dim=1), c * h.norm(dim=1), atol=1e-6), \
        'trap1 ps norm identity'
    # perp rho identity with dose 0.4
    uc = h @ ut
    hp = h - 0.4 * (h - uc[:, None] * ut[None, :])
    rho = (hp.norm(dim=1) / h.norm(dim=1)).numpy()
    pr = (h @ u).numpy() ** 2 / (h.numpy() ** 2).sum(axis=1)
    expect = np.sqrt(pr + 0.6 ** 2 * (1 - pr))
    assert np.allclose(rho, expect, atol=1e-4), 'trap1 rho identity'
    log('trap1 ps-scale + rho math PASS')
    log('selftest ALL PASS (trap3 = GPU-stage anchors)')


def run_smoke():
    log('smoke begin (glm4-9b, subset entities=6)')
    m20 = json.loads((P53.SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)[:6]
    from kv_bf_glm9 import Engine
    model = Engine()
    u, _ = P53.load_axis()
    cand = cand_ids_of(model)
    cloze = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    L0, _ = run_arm(model, cloze, 'none', u, None)
    mb = P53.cloze_margins(L0, es, e2g, cand)
    assert np.isfinite(mb).all() and np.mean(mb) > 0
    log(f'smoke A0 mean={np.mean(mb):.4f}')
    Lp, rho = run_arm(model, cloze, 'perp', u, DOSE)
    Ls, _ = run_arm(model, cloze, 'scale_ps', u, rho)
    mp = P53.cloze_margins(Lp, es, e2g, cand)
    ms = P53.cloze_margins(Ls, es, e2g, cand)
    n = len(es)
    log(f'smoke perp dm={np.mean([mp[i] - mb[i] for i in range(n)]):.4f}'
        f' ps dm={np.mean([ms[i] - mb[i] for i in range(n)]):.4f}')
    model.close()
    log('smoke OK')


def run_main():
    log('main begin (glm4-9b, 4 arms)')
    m20 = json.loads((P53.SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    cloze = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    from kv_bf_glm9 import Engine
    model = Engine()
    u, _ = P53.load_axis()
    cand = cand_ids_of(model)
    n = len(es)
    t0 = time.time()

    L0, _ = run_arm(model, cloze, 'none', u, None)
    mb = P53.cloze_margins(L0, es, e2g, cand)
    a0 = float(np.mean(mb))
    log(f'A0 mean={a0:.4f}')
    assert abs(a0 - A0_ANCHOR) < 1e-6, f'trap3 A0 {a0}'

    Lp, rho = run_arm(model, cloze, 'perp', u, DOSE)
    mp = P53.cloze_margins(Lp, es, e2g, cand)
    dm_perp = float(np.mean([mp[i] - mb[i] for i in range(n)]))
    assert abs(dm_perp - PERP04_ANCHOR) < 5e-4, \
        f'trap3 perp {dm_perp} vs {PERP04_ANCHOR}'
    log(f'perp@0.4 dm={dm_perp:.4f} rho_med={np.median(rho):.4f}')

    Lc, _ = run_arm(model, cloze, 'scale', u, float(np.mean(rho)))
    mc = P53.cloze_margins(Lc, es, e2g, cand)
    dm_const = float(np.mean([mc[i] - mb[i] for i in range(n)]))
    assert abs(dm_const - CONST_ANCHOR) < 5e-4, \
        f'trap3 const {dm_const} vs {CONST_ANCHOR}'
    log(f'R_scale_const dm={dm_const:.4f} '
        f'(c={np.mean(rho):.5f} unrounded)')
    log('trap3 anchors PASS')

    Ls, _ = run_arm(model, cloze, 'scale_ps', u, rho)
    ms = P53.cloze_margins(Ls, es, e2g, cand)
    dm_ps = float(np.mean([ms[i] - mb[i] for i in range(n)]))
    log(f'R_scale_ps dm={dm_ps:.4f} elapsed={time.time() - t0:.0f}s')
    model.close()

    from scipy.stats import spearmanr
    dm_ent = np.array([mp[i] - mb[i] for i in range(n)])
    rho_ent = np.array([rho[i * 7:(i + 1) * 7].mean()
                        for i in range(n)])
    sp, sp_p = spearmanr(dm_ent, rho_ent)

    g_n4 = bool(dm_ps >= 0.5 * dm_perp and dm_ps >= 0.10)
    g_n5 = ('PS_NOT_WORSE' if dm_ps >= dm_const - 0.05
            else 'CONST_EXCESS')
    verdict = (f'{"NORM_ACCOUNT_TIGHTENED" if g_n4 else "WEAKENED"}'
               f'|{g_n5}')
    res = {'meta': {'phase': 4076, 'model': 'glm4-9b',
                    'n_prompts': len(cloze)},
           'a0_margin_mean': a0,
           'dm': {'perp@0.4': round(dm_perp, 4),
                  'R_scale_const': round(dm_const, 4),
                  'R_scale_ps': round(dm_ps, 4)},
           'rho_med': round(float(np.median(rho)), 4),
           'spearman_dm_rho': {'rho_s': round(float(sp), 3),
                               'p': round(float(sp_p), 5)},
           'gates': {'G_N4_tightened': g_n4, 'G_N5': g_n5},
           'verdict': verdict}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f'gates: {res["gates"]} spearman={sp:.3f} p={sp_p:.4f}')
    log(f'VERDICT: {verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
