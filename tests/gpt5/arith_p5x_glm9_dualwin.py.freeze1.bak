# -*- coding: utf-8 -*-
"""P5x (Phase 3884): dual-window composite intervention across the
storage-readout transition (L36 patch + L38 patch, few-shot addition ones
factor). Tests whether subspace patching remains effective past the L38
natural-state dip (TRANSITION-BYPASS) or conflicts with formed readout
(L38-CONFLICT). E1: patched-run displacement dynamics L37-39.

Prereg: ARITH_P5X_GLM9_DUALWIN_PREREG_v1.md (gates frozen).
Verdicts: TRANSITION-BYPASS / PARTIAL-BYPASS / L38-CONFLICT /
REPLICATION-DRIFT / MACHINERY-FAIL.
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
import arith_p5g_glm9_arithfloor as P5G  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, flip_rate, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5x_glm9_dualwin'
SEED = 38691
N = 200
SMOKE_N = 24
N_BLOCKS = 40
W1, W2 = 36, 38
CAP_AFTER = (37, 38, 39)
RAND_K = 16
REPL_GATE = 0.6      # A36 replication floor
RAND_GATE = 0.1      # control flip ceiling
BYPS_TOL = 0.05      # composite vs A36 tolerance
CONF_TOL = 0.05      # composite vs A38 tolerance


def verdict_from(f36, f38, fcomp, frand):
    if f36 < REPL_GATE:
        return 'REPLICATION-DRIFT'
    if frand > RAND_GATE:
        return 'MACHINERY-FAIL'
    if fcomp >= f36 - BYPS_TOL:
        return 'TRANSITION-BYPASS'
    if fcomp <= f38 + CONF_TOL:
        return 'L38-CONFLICT'
    return 'PARTIAL-BYPASS'


def report(vname, arms, dyn, sanity, smoke):
    msgs = {
        'TRANSITION-BYPASS':
            ('TRANSITION-BYPASS（E2）：L36+L38 复合 patch 与 L36 单 patch 同效'
             '——子空间干预跨越相变点仍完全有效，L38 flip 回落是自然状态性质，'
             '非下游强制擦除。'),
        'PARTIAL-BYPASS':
            ('PARTIAL-BYPASS（E2）：复合 patch 介于 A36 与 A38 之间——'
             'L38 重施加部分有效，相变点处存在部分冲突。'),
        'L38-CONFLICT':
            ('L38-CONFLICT（E2）：复合 patch 降至 A38 水平——读出段与子空间'
             '再施加冲突，L37-38 的状态重组是必需环节。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：A36 基线 flip<0.6，P5t 锚未复现——'
             '判决不进账本，先查复现性。'),
        'MACHINERY-FAIL':
            ('MACHINERY-FAIL：rand 对照 flip>0.1——机器缺陷，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3884, prereg='ARITH_P5X_GLM9_DUALWIN_PREREG_v1.md',
                arms=arms, dynamics=dyn, sanity=sanity)


def capture_nat(model, prompts, windows):
    """Natural last-position states after blocks in `windows` + final logits
    restricted to the 100-token table. Accumulates blocks 0..b correctly."""
    Hs = {w: [] for w in windows}
    LG = []
    with model.t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            for b in range(N_BLOCKS):
                xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                if b in windows:
                    Hs[b].append(xb[:, -1].float().cpu().numpy())
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
    Hs = {w: np.concatenate(v, 0) for w, v in Hs.items()}
    return Hs, np.concatenate(LG, 0)


def run_arms(model, prompts, pairs, sites, capture_after):
    """Multi-site patch with downstream capture.

    sites: list of dict(w, H (n,d) natural state, D (n,d) pre-projected
    deltas aligned to pairs order, V (d,k) orthonormal).
    capture_after: blocks after which to capture last-position state.
    Returns (LG (n, vocab) float, caps {b: (n,d) np float32})."""
    order = sorted(sites, key=lambda s: s['w'])
    LG, caps = [], {b: [] for b in capture_after}
    with model.t.no_grad():
        for st in range(0, len(prompts), BATCH):
            chunk = list(range(st, min(st + BATCH, len(prompts))))
            xb, ang, mask = prepare(model, [prompts[i] for i in chunk])
            for b in range(N_BLOCKS):
                xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                site = next((s for s in order if s['w'] == b), None)
                if site is not None:
                    Vt = site['V'].astype(np.float32)
                    for row, gi in enumerate(chunk):
                        pd = pairs[gi]
                        h0 = model.t.tensor(site['H'][pd['i']],
                                            dtype=xb.dtype, device='cuda')
                        dv = model.t.tensor(
                            np.asarray(site['D'][gi], dtype=np.float32),
                            dtype=xb.dtype, device='cuda')
                        xb[row, -1] = h0 + dv
                if b in capture_after:
                    caps[b].append(xb[:, -1].float().cpu().numpy())
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
    return np.concatenate(LG, 0), \
        {b: np.concatenate(v, 0) for b, v in caps.items()}


def lens_of(Hw, tok_arr, pairs, model):
    """Logit lens of given states: margin lg[ci]-lg[cj] median, top1==ci."""
    import torch
    norm_mod = model.decoder.norm
    p = next(norm_mod.parameters())
    xb_t = torch.from_numpy(np.ascontiguousarray(Hw)).to(
        p.device, dtype=p.dtype)
    with model.t.no_grad():
        lg = model.model.lm_head(norm_mod(xb_t))
    lg = lg.detach().cpu().float().numpy()[:, tok_arr]
    margins, top1 = [], []
    for row, pd in enumerate(pairs):
        margins.append(float(lg[row, pd['ci']] - lg[row, pd['cj']]))
        top1.append(int(np.argmax(lg[row]) == pd['ci']))
    return dict(margin_med=round(float(np.median(margins)), 4),
                top1_ci=round(float(np.mean(top1)), 4))


def flips_of(LG, tok_arr, pairs):
    per = []
    for row, pd in enumerate(pairs):
        per.append(flip_rate(LG[row, tok_arr], pd['ci'], pd['cj']))
    return round(float(np.mean(per)), 6)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n = SMOKE_N if smoke else N
    rows, src_rows, pairs = P5G.gen_add_fewshot(n, seed=SEED)
    model = Engine()
    try:
        tok_tab, tok_arr = P5G.digit_token_table(model)
        p_orig = [r['prompt'] for r in rows]
        p_src = [r['prompt'] for r in src_rows]

        print('== Pass A: natural capture ==', flush=True)
        Hn, LG_nat = capture_nat(model, p_orig, (W1, W1 + 1, W2, 39))
        Hout1 = P5F.forward_src_last(model, p_src, W1)
        Hout2 = P5F.forward_src_last(model, p_src, W2)

        # capture self-check gates
        sanity = {}
        for w, H in Hn.items():
            std = float(H.std(axis=0).mean())
            nn = float(np.linalg.norm(H, axis=1).mean())
            sanity[f'L{w}'] = dict(std=round(std, 4), norm=round(nn, 2))
            assert std > 0 and nn > 5, (w, std, nn)

        floor = behavioural_floor_local(model, rows, tok_arr)
        print(f'floor: acc={floor["acc"]:.4f}', flush=True)

        units = [r['units'] for r in rows]
        V36 = colour_space(Hn[W1], units, classes=sorted(set(units)))
        V38 = colour_space(Hn[W2], units, classes=sorted(set(units)))
        rng = np.random.default_rng(SEED)
        Q1, _ = np.linalg.qr(rng.standard_normal((Hn[W1].shape[1], RAND_K)))
        Q2, _ = np.linalg.qr(rng.standard_normal((Hn[W2].shape[1], RAND_K)))

        D1 = np.stack([V36 @ (V36.T @ (Hout1[pd['si']] - Hn[W1][pd['i']]))
                       for pd in pairs])
        D2 = np.stack([V38 @ (V38.T @ (Hout2[pd['si']] - Hn[W2][pd['i']]))
                       for pd in pairs])
        D1r = np.stack([Q1 @ (Q1.T @ (Hout1[pd['si']] - Hn[W1][pd['i']]))
                        for pd in pairs])
        D2r = np.stack([Q2 @ (Q2.T @ (Hout2[pd['si']] - Hn[W2][pd['i']]))
                        for pd in pairs])

        arms = {}
        dyn = {}
        configs = {
            'A36': [dict(w=W1, H=Hn[W1], D=D1, V=V36)],
            'A38': [dict(w=W2, H=Hn[W2], D=D2, V=V38)],
            'ACOM': [dict(w=W1, H=Hn[W1], D=D1, V=V36),
                     dict(w=W2, H=Hn[W2], D=D2, V=V38)],
            'ARAND': [dict(w=W1, H=Hn[W1], D=D1r, V=Q1),
                      dict(w=W2, H=Hn[W2], D=D2r, V=Q2)],
        }
        for name, sites in configs.items():
            LG, caps = run_arms(model, p_orig, pairs, sites, CAP_AFTER)
            arms[name] = dict(flip=flips_of(LG, tok_arr, pairs))
            if name == 'A36':
                # E1: displacement dynamics of patched run
                dyn = displacement_dyn(caps, Hn, V36, pairs, model, tok_arr)
            print(f'-- {name}: flip {arms[name]["flip"]:.3f}', flush=True)

        f36 = arms['A36']['flip']
        f38 = arms['A38']['flip']
        fc = arms['ACOM']['flip']
        fr = arms['ARAND']['flip']
        vname = verdict_from(f36, f38, fc, fr)
        body = report(vname, arms, dyn,
                      dict(floor=floor, capture=sanity), smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f'GATES: f36={f36:.3f} f38={f38:.3f} fcom={fc:.3f} '
              f'frand={fr:.3f}', flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def behavioural_floor_local(model, rows, tok_arr):
    t = model.t
    preds = []
    with t.no_grad():
        for st in range(0, len(rows), BATCH):
            xb, ang, mask = prepare(
                model, [r['prompt'] for r in rows[st:st + BATCH]])
            for b in range(N_BLOCKS):
                xb = forward_blocks(model, xb, ang, mask, b, b + 1)
            lg = model.model.lm_head(model.decoder.norm(xb))[:, -1]
            preds.append(lg.detach().cpu().float().numpy())
    LG = np.concatenate(preds, 0)[:, tok_arr]
    ok = [int(np.argmax(LG[i]) == rows[i]['ci']) for i in range(len(rows))]
    return dict(acc=round(float(np.mean(ok)), 4))


def displacement_dyn(caps, Hn, V36, pairs, model, tok_arr):
    """Patch-induced displacement d_p = Hpatch_w - Hnat_w: norm + subspace
    share + lens of patched states."""
    out = {}
    for b in CAP_AFTER:
        dp = caps[b] - Hn[b]
        nrm = np.linalg.norm(dp, axis=1)
        share = np.linalg.norm(dp @ V36, axis=1) / np.maximum(nrm, 1e-12)
        out[str(b)] = dict(
            disp_norm=round(float(np.mean(nrm)), 4),
            subspace_share=round(float(np.mean(share)), 4))
    return out


def selftest():
    # 1) verdict tree
    assert verdict_from(0.9, 0.4, 0.88, 0.0) == 'TRANSITION-BYPASS'
    assert verdict_from(0.9, 0.4, 0.80, 0.0) == 'PARTIAL-BYPASS'
    assert verdict_from(0.9, 0.4, 0.42, 0.0) == 'L38-CONFLICT'
    assert verdict_from(0.5, 0.4, 0.4, 0.0) == 'REPLICATION-DRIFT'
    assert verdict_from(0.9, 0.4, 0.4, 0.3) == 'MACHINERY-FAIL'

    # 2) projected delta roundtrip: d in span(V) -> patch exact
    rng = np.random.default_rng(0)
    d = 64
    V, _ = np.linalg.qr(rng.standard_normal((d, 8)))
    x = rng.standard_normal(d)
    dp = V @ (V.T @ (x * 3))  # source delta in-span
    assert np.allclose(dp, V @ (V.T @ dp)) and \
        np.linalg.norm(dp - V @ (V.T @ x * 3)) < 1e-8

    # 3) displacement share: in-span displacement -> share 1
    din = V @ rng.standard_normal(8)
    share = np.linalg.norm(din @ V) / np.linalg.norm(din)
    assert abs(share - 1.0) < 1e-8
    dout = rng.standard_normal(d)
    sh2 = np.linalg.norm(dout @ V) / np.linalg.norm(dout)
    assert sh2 < 0.6

    # 4) site ordering: run_arms plan sorted by w
    sites = [dict(w=38), dict(w=36)]
    assert [s['w'] for s in sorted(sites, key=lambda s: s['w'])] == [36, 38]

    # 5) report shape
    assert isinstance(report('PARTIAL-BYPASS', {}, {}, {}, True), dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
