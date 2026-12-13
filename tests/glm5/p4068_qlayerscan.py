"""P4068 qwen per-layer axis ablation scan (Qwen3-14B, light GPU).
Adjudicates P4067's falsifiable prediction: axis damage band shifted
(H1) vs axis not a behavioral channel anywhere (H2). Design mirrors
frozen P4063 (layer grid, dose 0.5); qwen axis = per-layer P4059/P4067
frozen recipe; cloze margins identical to P4063/P4067.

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
from p3962_d2_qwen14_cross import build_batch       # noqa: E402
import p4053_causaxis as P53                        # noqa: E402
import p4063_layerloc as P63                        # noqa: E402
import p4067_qweninject as P67                      # noqa: E402

RES = ROOT / 'tests/glm5/result/p4068_qlayerscan'
N_LAYERS = 40
BATCH = 72
ABL_LAYERS = (20, 24, 26, 28, 30, 32, 34, 36)
DOSE = 0.5
SEED = 4068


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_logits_ablate_l(model, prompts, mode, dirv, dose, abl_l,
                        col_off=1):
    """Per-layer variant of P53.run_logits_ablate (same math, abl_l
    parameterized; reuses P63 forward_blocks/run_blocks_tail)."""
    out = []
    for st, ids, vb, pos, mask, width in P63._batches(model, prompts):
        r = width - 1 - col_off
        assert bool(vb[:, r].all()), f'col {r} not all content'
        xb = P63.forward_blocks(model, ids, pos, mask, width, abl_l)
        if mode != 'none' and dose > 0:
            ut = torch.from_numpy(np.ascontiguousarray(
                np.asarray(dirv, dtype=np.float32))).to(xb.device)
            h = xb[range(ids.shape[0]), r].float()
            uc = h @ ut
            if mode == 'axis' or mode == 'rand':
                h2 = h - dose * uc[:, None] * ut[None, :]
            elif mode == 'perp':
                h2 = h - dose * (h - uc[:, None] * ut[None, :])
            else:
                raise ValueError(mode)
            xb[range(ids.shape[0]), r] = h2.to(xb.dtype)
        xb = P63.run_blocks_tail(model, xb, ids, pos, mask, width, abl_l)
        lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
        assert np.isfinite(lg).all(), 'logits not finite'
        out.append(lg)
    return np.concatenate(out, axis=0)


def run_arms_at(model, es, e2g, cand_ids, mb, L, rng):
    """axis/perp/rand at layer L with that layer's axis."""
    u, M, classes = P67.load_axis_qwen(L)
    row = {}
    La = run_logits_ablate_l(model, CLOZE, 'axis', u, DOSE, L)
    ma = P63.cloze_margins(La, es, e2g, cand_ids)
    row['axis'] = float(np.mean([ma[i] - mb[i] for i in range(len(es))]))
    Lp = run_logits_ablate_l(model, CLOZE, 'perp', u, DOSE, L)
    mp = P63.cloze_margins(Lp, es, e2g, cand_ids)
    row['perp'] = float(np.mean([mp[i] - mb[i] for i in range(len(es))]))
    return row, u, M


CLOZE = None


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H = 64
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    h_par = rng.standard_normal((8, H)) * (u[None, :] * 3.0 + 0.1)
    # trap1: injection math (same identities as P4067)
    ut = torch.from_numpy(np.ascontiguousarray(
        u.astype(np.float32)))
    h = torch.from_numpy(np.ascontiguousarray(
        h_par.astype(np.float32)))
    uc = h @ ut
    h1 = h - 1.0 * uc[:, None] * ut[None, :]
    assert float((h1 @ ut).abs().max()) < 1e-5, 'trap1 axis@1 not zeroed'
    h2 = h - 0.5 * (h - uc[:, None] * ut[None, :])
    d_perp = h2 - (h2 @ ut)[:, None] * ut[None, :]
    d_orig = h_par - (h_par @ u)[:, None] * u
    assert np.allclose(d_perp.numpy(), 0.5 * d_orig, atol=1e-5), \
        'trap1 perp scale'
    mu = rng.standard_normal(H)
    mu /= np.linalg.norm(mu)
    h3 = h - 0.5 * (h @ ut)[:, None] * ut[None, :]
    h4 = h - 0.5 * (h @ -ut)[:, None] * (-ut)[None, :]
    assert float((h3 - h4).abs().max()) < 1e-5, 'trap1 sign dependence'
    log('trap1 injection math PASS')
    # trap2: axis anchor vs P4067 frozen L35 axis
    u35, M35, _ = P67.load_axis_qwen(35)
    u67, M67, _ = P67.load_axis_qwen()
    med = float(np.median(np.abs(M35 @ u67)))
    assert abs(float(u35 @ u67) - 1.0) < 1e-8, 'trap2 axis mismatch'
    assert med >= 0.5, f'trap2 op align med={med}'
    log(f'trap2 axis anchor PASS (cos=1.0, op align med={med:.3f})')
    # trap3: A0 determinism anchor checked in smoke/main (GPU)
    log('selftest ALL PASS (trap3 = GPU-stage anchor)')


def run_smoke():
    global CLOZE
    log('smoke begin (qwen14, subset entities=6, L34 only)')
    m20 = json.loads((P67.SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)[:6]
    from kv_bf_qwen14 import Engine
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0]
                for g in P53.PARENTS]
    cloze = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    L0 = run_logits_ablate_l(model, cloze, 'none', None, 0.0, 34)
    mb = P63.cloze_margins(L0, es, e2g, cand_ids)
    log(f'smoke A0 margin mean={np.mean(mb):.4f} min={np.min(mb):.4f}')
    u, _, _ = P67.load_axis_qwen(34)
    La = run_logits_ablate_l(model, cloze, 'axis', u, DOSE, 34)
    ma = P63.cloze_margins(La, es, e2g, cand_ids)
    log(f'smoke axis@34 dose0.5 mean dm='
        f'{np.mean([ma[i] - mb[i] for i in range(len(es))]):.4f}')
    model.close()
    mb = np.asarray(mb)
    assert np.isfinite(mb).all() and mb.mean() > 0, \
        f'smoke A0 margins invalid: mean={mb.mean()}'
    log('smoke OK')


def run_main():
    global CLOZE
    log('main begin (qwen14, 19 forward arms)')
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
    L0 = run_logits_ablate_l(model, CLOZE, 'none', None, 0.0, 34)
    mb = P63.cloze_margins(L0, es, e2g, cand_ids)
    log(f'A0 margin mean={np.mean(mb):.4f}')
    # trap3: deterministic anchor vs P4067 frozen A0
    a67 = json.loads((ROOT / 'tests/glm5/result/p4067_qweninject/'
                      'report_main.json').read_text(
        encoding='utf-8'))['a0_margin_mean']
    assert abs(float(np.mean(mb)) - a67) < 1e-6, \
        f'trap3 A0 anchor mismatch: {np.mean(mb)} vs {a67}'
    log(f'trap3 A0 anchor PASS (= {a67:.4f})')

    profile = {}
    axes_used = {}
    for L in ABL_LAYERS:
        row, u, M = run_arms_at(model, es, e2g, cand_ids, mb, L, rng)
        profile[f'axis@{L}'] = row['axis']
        profile[f'perp@{L}'] = row['perp']
        axes_used[L] = float(np.median(np.abs(M @ u)))
        log(f'L{L}: axis dm={row["axis"]:.4f} perp dm={row["perp"]:.4f}'
            f' elapsed={time.time() - t0:.0f}s')
    for L in (30, 34):
        u, _, _ = P67.load_axis_qwen(L)
        vr = rng.standard_normal(u.shape[0])
        vr -= u * (vr @ u)
        vr /= np.linalg.norm(vr)
        Lr = run_logits_ablate_l(model, CLOZE, 'rand', vr, DOSE, L)
        mr = P63.cloze_margins(Lr, es, e2g, cand_ids)
        profile[f'rand@{L}'] = float(np.mean(
            [mr[i] - mb[i] for i in range(len(es))]))
        log(f'L{L}: rand dm={profile[f"rand@{L}"]:.4f}')
    model.close()

    res = {'meta': {'phase': 4068, 'model': 'Qwen3-14B', 'dose': DOSE,
                    'abl_layers': list(ABL_LAYERS),
                    'n_prompts': len(CLOZE)},
           'a0_margin_mean': float(np.mean(mb)),
           'profile': {k: round(v, 4) for k, v in profile.items()},
           'axis_selfalign_med': {str(L): round(v, 3)
                                  for L, v in axes_used.items()}}
    # gates
    ax_dm = {L: profile[f'axis@{L}'] for L in ABL_LAYERS}
    g_q1 = False
    band_layers = []
    for i in range(len(ABL_LAYERS) - 1):
        if (ax_dm[ABL_LAYERS[i]] <= -0.10
                and ax_dm[ABL_LAYERS[i + 1]] <= -0.10):
            g_q1 = True
            band_layers = [ABL_LAYERS[i], ABL_LAYERS[i + 1]]
    g_q2 = bool(all(abs(v) < 0.10 for v in ax_dm.values()))
    g_q3 = any(profile[f'perp@{L}'] >= 0.15 and ax_dm[L] <= -0.10
               for L in ABL_LAYERS)
    res['gates'] = {'G-Q1_enable_shifted': g_q1,
                    'G-Q1_band': band_layers,
                    'G-Q2_axis_not_channel': g_q2,
                    'G-Q3_denoise_somewhere': g_q3}
    if g_q1:
        peak = min(ABL_LAYERS, key=lambda L: ax_dm[L])
        verdict = f'ENABLE_SHIFTED@{peak}'
    elif g_q2:
        verdict = 'AXIS_NOT_CHANNEL_QWEN'
    else:
        verdict = 'MIXED_LOCALIZED'
    if g_q3:
        verdict += '|DENOISE_SOMEWHERE'
    else:
        verdict += '|DENOISE_ABSENT'
    res['verdict'] = verdict

    # rand sanity
    res['rand_sanity'] = bool(all(abs(profile[f'rand@{L}']) < 0.30
                                  for L in (30, 34)))

    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    log(f'verdict={verdict}')
    log(f"gates={res['gates']}")
    log(f"rand_sanity={res['rand_sanity']}")
    log('main done')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
