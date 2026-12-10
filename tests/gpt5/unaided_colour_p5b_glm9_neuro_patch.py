# -*- coding: utf-8 -*-
"""P5b (Phase 3860): GLM-9B neuron-level intervention vs 10-dim subspace patch.

P3m (3855) proved the carrying window L30+ with 10-dim residual subspace patches;
the parameter-level carrier is unknown. This round swaps the ACTIVATION VALUES of
the top-K colour-selective MLP neurons (P5a census roster, selection on the
independent P3i material) at the carrying blocks, value-replacement patch:
  hh[block b, last position, idx_top] <- hh_src[idx_top]
against matched controls (rand coords / mismatched source) and the P3m 10-dim
subspace patch at the same blocks (consistency anchor).
Stage 1 gate (P3m scan_gate, same form): adj = (med_neuro - med_rand)/sd_rand >= 3
AND flip_neuro > flip_mism. Stage 2: K dose {64,128,256,512} at the best window.
Verdicts: NEURO-CARRIER-LOCALIZED / NEURO-CARRIER-DIFFUSE / NEURO-INSULATED /
SUBSPACE-DOMINANT / MIXED. Prereg: COLOUR_P5B_GLM9_NEURO_PATCH_PREREG_v1.md
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    gen_rows, forward_blocks, prepare, colour_space, delta_flip, flip_rate,
    dose_monotone, run_patch_at, WINDOWS, SMOKE_WINDOWS, K_PRIMES, BATCH)

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5b_glm9_neuro_patch'
P5A_NNZ = REPO / 'tests/gpt5/result/unaided_colour_p5a_glm9_neuron_census/nn_capture.npz'
P3I_META = REPO / 'tests/gpt5/result/unaided_colour_p3i_glm9_hrank_collect/meta.jsonl'
SEED = 38601
K_MAIN = 256
KS_DOSE = (64, 128, 256, 512)
LOCALIZE_FLIP = 0.5
ADJ_GATE = 3.0
INTERV_WINDOWS = WINDOWS                    # (20, 24, 30, 36, 38)
N_BLOCKS = 40


# ---------- neuron roster from P5a census (frozen selection rule) ----------

def onehot(labels):
    labs = sorted(set(labels))
    lut = {v: i for i, v in enumerate(labs)}
    P = np.zeros((len(labels), len(labs)), dtype=np.float32)
    for i, v in enumerate(labels):
        P[i, lut[v]] = 1.0
    return P


def p3i_colour_labels():
    meta = [json.loads(l) for l in P3I_META.read_text(encoding='utf-8').splitlines() if l.strip()]
    return np.array([m['color'] for m in meta])


def eta2_vec(A, labels):
    P = onehot(list(labels))
    T = P.T @ A.astype(np.float64)
    ttot = A.astype(np.float64).sum(0)
    sst = (A.astype(np.float64) ** 2).sum(0) - ttot * ttot / A.shape[0]
    ssb = (T * T / P.sum(0)[:, None]).sum(0) - ttot * ttot / A.shape[0]
    e = np.where(sst > 1e-12, ssb / np.maximum(sst, 1e-30), 0.0)
    return np.clip(e, 0.0, 1.0)


def roster_for_block(b, k):
    """Top-k pooled eta^2 colour neurons at block b from P5a nn_capture.npz."""
    z = np.load(P5A_NNZ)
    A = z[f'NN_L{b}']
    z.close()
    e = eta2_vec(A, p3i_colour_labels())
    return np.argsort(-e)[:k].astype(np.int64).copy()


def roster_transfer(HH, labels, idx):
    """Descriptive: roster neuron eta^2 on the intervention-material base HH."""
    e = eta2_vec(HH[:, idx], labels)
    return round(float(e.mean()), 6)


# ---------- GPU machinery ----------

def forward_full_capture(model, prompts, windows):
    """Full forward; final logits + per-window (Hout after block b, HH of block b)."""
    t = model.t
    Hw = {w: [] for w in windows}
    HHw = {w: [] for w in windows}
    LG = []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            for b in range(N_BLOCKS):
                with model.block(b) as layer:
                    q_, k_, v_ = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q_, k_, v_, mask).reshape_as(xb)
                    p = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(p)
                    hh = model.mlp_hidden(layer, h)
                    if b in windows:
                        HHw[b].append(hh[:, -1].float().cpu().numpy())
                    xb = p + layer.mlp.down_proj(hh)
                    if b in windows:
                        Hw[b].append(xb[:, -1].float().cpu().numpy())
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'base packet {st // BATCH + 1}/{(len(prompts) + BATCH - 1) // BATCH}',
                  flush=True)
    return ({w: np.concatenate(v, 0) for w, v in Hw.items()},
            {w: np.concatenate(v, 0) for w, v in HHw.items()},
            np.concatenate(LG, 0))


def forward_src_capture(model, prompts, b):
    """Forward to block b (inclusive); capture HH (block-b neuron acts) and
    Hout (residual after block b), last position."""
    t = model.t
    HH, Hout = [], []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            xb = forward_blocks(model, xb, ang, mask, 0, b)
            with model.block(b) as layer:
                q_, k_, v_ = model.qkv(layer, xb, ang)
                z = model.attention(layer, q_, k_, v_, mask).reshape_as(xb)
                p = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(p)
                hh = model.mlp_hidden(layer, h)
                HH.append(hh[:, -1].float().cpu().numpy())
                xb = p + layer.mlp.down_proj(hh)
            Hout.append(xb[:, -1].float().cpu().numpy())
            print(f'src[L{b}] packet {st // BATCH + 1}/{(len(prompts) + BATCH - 1) // BATCH}',
                  flush=True)
    return np.concatenate(HH, 0), np.concatenate(Hout, 0)


def run_neuro_patch(model, prompts, HH_src, b, idx_arr, pairs, src_perm=None):
    """Value-replacement neuron patch at block b, last position; -> colour-token
    logits is done by caller; returns full last-position logits (n, vocab)."""
    t = model.t
    idx_cuda = t.tensor(idx_arr, device='cuda')
    LG = []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            chunk_idx = list(range(st, min(st + BATCH, len(prompts))))
            xb, ang, mask = prepare(model, [prompts[i] for i in chunk_idx])
            xb = forward_blocks(model, xb, ang, mask, 0, b)
            with model.block(b) as layer:
                q_, k_, v_ = model.qkv(layer, xb, ang)
                z = model.attention(layer, q_, k_, v_, mask).reshape_as(xb)
                p = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(p)
                hh = model.mlp_hidden(layer, h)
                for row, gi in enumerate(chunk_idx):
                    srow = gi if src_perm is None else int(src_perm[gi])
                    vals = HH_src[srow][idx_arr]
                    hh[row, -1].index_copy_(0, idx_cuda,
                                            t.tensor(vals, dtype=xb.dtype, device='cuda'))
                xb = p + layer.mlp.down_proj(hh)
            xb = forward_blocks(model, xb, ang, mask, b + 1, N_BLOCKS)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'neuro[L{b}] packet {st // BATCH + 1}/{(len(prompts) + BATCH - 1) // BATCH}',
                  flush=True)
    return np.concatenate(LG, 0)


# ---------- scoring (P3m-isomorphic) ----------

def scan_gate(med_color, med_rand, sd_rand, flip_color, flip_mism):
    adj = (med_color - med_rand) / max(sd_rand, 1e-12)
    gain = med_color - med_rand
    passed = bool(adj >= ADJ_GATE and gain >= 0.0 and flip_color > max(flip_mism, 0.0))
    return passed, round(adj, 3), round(gain, 4)


def score_arm(LG, LG_base_c, tok_ids_np, pairs):
    dfs, fls = [], []
    for row, pd in enumerate(pairs):
        lg = LG[row, tok_ids_np]
        dfs.append(delta_flip(lg, LG_base_c[pd['i']], pd['ci'], pd['cj']))
        fls.append(flip_rate(lg, pd['ci'], pd['cj']))
    return dict(median=round(float(np.median(dfs)), 6),
                sd=round(float(np.std(dfs, ddof=1)), 6),
                flip=round(float(np.mean(fls)), 6), dfs=dfs)


# ---------- verdict ----------

def verdict_from(win_stats, dose_result, subspace_stats):
    neu = [w for w in win_stats if win_stats[w]['passed']]
    sub = [w for w in subspace_stats if subspace_stats[w]['passed']]
    if neu and dose_result is not None:
        if dose_result['monotone'] and dose_result['flip128'] >= LOCALIZE_FLIP:
            return 'NEURO-CARRIER-LOCALIZED'
        if dose_result['monotone']:
            return 'NEURO-CARRIER-DIFFUSE'
        return 'MIXED'
    if not neu and not sub:
        return 'NEURO-INSULATED'
    if not neu and sub:
        return 'SUBSPACE-DOMINANT'
    return 'MIXED'


def report(vname, win_stats, dose_result, subspace_stats, transfer, smoke):
    if vname == 'NEURO-CARRIER-LOCALIZED':
        msg = ('NEURO-CARRIER-LOCALIZED（E2）：top-K 色神经元值替换在承载窗以中小 K 翻转行为'
               f"（flip@K128={dose_result['flip128']:.2f}，剂量单调）——参数级承载通道打开，"
               '色通路局部化于普查骨干。')
    elif vname == 'NEURO-CARRIER-DIFFUSE':
        msg = ('NEURO-CARRIER-DIFFUSE（E2）：神经元级干预只在较大 K 下翻转（flip@K128<0.5）'
               '——承载分布于大量神经元，分布式编码预言在参数级成立。')
    elif vname == 'NEURO-INSULATED':
        msg = ('NEURO-INSULATED（E2）：全部窗神经元级值替换不过门——神经元坐标与子空间坐标'
               '同样绝缘，存储带判据延伸到参数级。')
    elif vname == 'SUBSPACE-DOMINANT':
        msg = ('SUBSPACE-DOMINANT（E2）：子空间 patch 过门而神经元级不过——有效承载方向'
               '不在普查骨干神经元张成的参数空间内，双重分布式。')
    else:
        msg = 'MIXED（D16）：门结果部分成立，如实并列。'
    return dict(verdict=vname, e_class='E2', msg=msg, smoke=smoke, phase=3860,
                prereg='COLOUR_P5B_GLM9_NEURO_PATCH_PREREG_v1.md',
                gates=dict(neuro_windows=[w for w in win_stats if win_stats[w]['passed']],
                           subspace_windows=[w for w in subspace_stats
                                             if subspace_stats[w]['passed']]),
                dose=dose_result, transfer=transfer,
                win_stats={str(k): v for k, v in win_stats.items()},
                subspace_stats={str(k): v for k, v in subspace_stats.items()})


# ---------- selftest ----------

def selftest():
    rng = np.random.default_rng(SEED)
    # 1) p3m machinery regression (frozen values)
    lg = np.zeros(20); lg[3] = 5.0; lg[7] = 1.0
    lb = np.zeros(20); lb[3] = 2.0; lb[7] = 3.0
    d = delta_flip(lg, lb, 3, 7)
    assert abs(d - ((1.0 - 5.0) - (3.0 - 2.0))) < 1e-12, d
    assert flip_rate(lg, 3, 7) == 0 and flip_rate(np.eye(20)[7], 3, 7) == 1
    assert dose_monotone([1.0, 2.0, 4.0]) and not dose_monotone([1.0, 0.5, 4.0])
    p, adj, gain = scan_gate(0.6, 0.0, 0.1, 0.5, 0.1)
    assert p and adj >= 3 and gain > 0
    p2, _, _ = scan_gate(0.6, 0.0, 0.1, 0.1, 0.5)
    assert not p2
    print('SELFTEST-1 p3m machinery regression ok', flush=True)
    # 2) index_copy semantics (CPU torch)
    import torch
    t = torch
    hh = t.zeros(2, 3, 6)
    idx = t.tensor([1, 4])
    src = t.tensor([[10., 20.], [30., 40.]])
    for row in range(2):
        hh[row, -1].index_copy_(0, idx, src[row])
    assert hh[0, 2, 1] == 10 and hh[0, 2, 4] == 20
    assert hh[1, 2, 1] == 30 and hh[1, 2, 4] == 40
    assert hh[0, 2, 0] == 0 and hh[0, 0, 1] == 0
    print('SELFTEST-2 index_copy patch semantics ok', flush=True)
    # 3) selection rule: synthetic eta^2 -> ordered top-k, no negative stride, reproducible
    A = rng.normal(0, 1, (66, 50)).astype(np.float32)
    lab = np.repeat(np.arange(11), 6)
    A[:, :8] += lab[:, None] * np.array([2., -1., 1., .5, -1.5, 2.5, -.5, 1.2])
    e = eta2_vec(A, lab)
    idx1 = np.argsort(-e)[:8].astype(np.int64).copy()
    idx2 = np.argsort(-e)[:8].astype(np.int64).copy()
    assert (idx1 == idx2).all() and set(idx1) == set(range(8))
    assert idx1.strides[0] > 0
    assert roster_transfer(A, lab, idx1) > 0.3
    print('SELFTEST-3 selection rule ok', flush=True)
    # 4) verdict branches
    ws_pass = {20: dict(passed=False), 36: dict(passed=True)}
    sub_pass = {36: dict(passed=True)}
    dose_ok = dict(monotone=True, flip128=0.7)
    dose_slow = dict(monotone=True, flip128=0.2)
    assert verdict_from(ws_pass, dose_ok, sub_pass) == 'NEURO-CARRIER-LOCALIZED'
    assert verdict_from(ws_pass, dose_slow, sub_pass) == 'NEURO-CARRIER-DIFFUSE'
    assert verdict_from({20: dict(passed=False)}, None, {20: dict(passed=False)}) == \
        'NEURO-INSULATED'
    assert verdict_from({20: dict(passed=False)}, None, sub_pass) == 'SUBSPACE-DOMINANT'
    assert isinstance(report('MIXED', {}, None, {}, {}, True), dict)
    print('SELFTEST-4 verdict branches ok', flush=True)
    # 5) material
    items, orig, src = gen_rows()
    assert len(items) == 66 and len(orig) == 66 and len(src) == 198
    assert all(len([s for s in src if s['item_id'] == o['item_id']]) == 3 for o in orig[:5])
    print('SELFTEST-5 material gen_rows ok (66/198)', flush=True)
    print('P5B-SELFTEST-OK', flush=True)


# ---------- smoke / main ----------

def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else INTERV_WINDOWS
    k_main = 64 if smoke else K_MAIN
    items, orig, src = gen_rows()
    if smoke:
        keep = {orig[i]['item_id'] for i in (0, 23, 45)}
        orig = [r for r in orig if r['item_id'] in keep]
        src = [r for r in src if r['item_id'] in keep]
        assert len(orig) == 3 and len(src) == 9
    model = Engine()
    try:
        tok_ids = [model.tok.encode(' ' + w, add_special_tokens=False) for w in
                   ['black', 'white', 'red', 'green', 'blue', 'yellow', 'purple',
                    'orange', 'brown', 'pink', 'gray']]
        assert all(len(x) == 1 for x in tok_ids), tok_ids
        tok_ids_np = np.array([x[0] for x in tok_ids])
        p_orig = [r['prompt'] for r in orig]
        p_src = [r['prompt'] for r in src]
        ci_all = [r['ci'] for r in orig]
        pairs = []
        for si, s in enumerate(src):
            i = next(j for j, r in enumerate(orig) if r['item_id'] == s['item_id'])
            pairs.append(dict(i=i, si=si, ci=s['ci'], cj=s['cj']))
        pC = [p_orig[pd['i']] for pd in pairs]

        print('== Pass A: originals (capture', windows, ') ==', flush=True)
        H_win, HH_win, LG_base = forward_full_capture(model, p_orig, windows)
        LG_base_c = LG_base[:, tok_ids_np]
        rng = np.random.default_rng(SEED + 1)
        win_stats, subspace_stats, raw = {}, {}, {}
        perm_global = rng.permutation(len(src))
        for w in windows:
            print(f'== window L{w}: source capture ==', flush=True)
            HH_src, Hout_src = forward_src_capture(model, p_src, w)
            idx_top = roster_for_block(w, k_main)
            idx_rand = rng.choice(13696, k_main, replace=False).astype(np.int64)
            # arms
            raw[f'L{w}:neuro'] = run_neuro_patch(model, pC, HH_src, w, idx_top,
                                                 pairs, src_perm=None)
            raw[f'L{w}:rand'] = run_neuro_patch(model, pC, HH_src, w, idx_rand,
                                                pairs, src_perm=None)
            raw[f'L{w}:mism'] = run_neuro_patch(model, pC, HH_src, w, idx_top,
                                                pairs, src_perm=perm_global)
            # subspace anchor (P3m protocol)
            V = colour_space(H_win[w], ci_all, classes=ci_all)
            D_color = [V @ (V.T @ (Hout_src[pd['si']] - H_win[w][pd['i']]))
                       for pd in pairs]
            raw[f'L{w}:sub'] = run_patch_at(model, pC, H_win[w], D_color, 1.0,
                                            pairs, w)
            sc = {n: score_arm(raw[f'L{w}:{n}'], LG_base_c, tok_ids_np, pairs)
                  for n in ('neuro', 'rand', 'mism', 'sub')}
            passed, adj, gain = scan_gate(sc['neuro']['median'], sc['rand']['median'],
                                          sc['rand']['sd'], sc['neuro']['flip'],
                                          sc['mism']['flip'])
            win_stats[w] = dict(passed=passed, adj=adj, gain=gain,
                                flip_neuro=sc['neuro']['flip'],
                                flip_rand=sc['rand']['flip'],
                                flip_mism=sc['mism']['flip'],
                                med_neuro=sc['neuro']['median'],
                                med_rand=sc['rand']['median'],
                                transfer=roster_transfer(HH_win[w],
                                                         np.array([r['ci'] for r in orig]),
                                                         idx_top))
            passed_s, adj_s, gain_s = scan_gate(sc['sub']['median'], sc['rand']['median'],
                                                sc['rand']['sd'], sc['sub']['flip'],
                                                sc['mism']['flip'])
            subspace_stats[w] = dict(passed=passed_s, adj=adj_s, gain=gain_s,
                                     flip_sub=sc['sub']['flip'],
                                     med_sub=sc['sub']['median'])
            print(f'window L{w}: neuro adj {adj} flip {sc["neuro"]["flip"]} | '
                  f'rand {sc["rand"]["flip"]} mism {sc["mism"]["flip"]} | '
                  f'sub adj {adj_s} flip {sc["sub"]["flip"]} | '
                  f'transfer {win_stats[w]["transfer"]}', flush=True)

        # ---- Stage 2: K dose at best neuro window ----
        dose_result = None
        passed_wins = [w for w in windows if win_stats[w]['passed']]
        if passed_wins:
            w_best = max(passed_wins, key=lambda w: win_stats[w]['adj'])
            print(f'== Stage 2: K dose at L{w_best} ==', flush=True)
            HH_src, _ = forward_src_capture(model, p_src, w_best)
            dose_flips = {}
            dose_meds = {}
            for k in KS_DOSE:
                if k == k_main:
                    dose_flips[k] = win_stats[w_best]['flip_neuro']
                    dose_meds[k] = win_stats[w_best]['med_neuro']
                    continue
                idx_top = roster_for_block(w_best, k)
                LG = run_neuro_patch(model, pC, HH_src, w_best, idx_top, pairs,
                                     src_perm=None)
                sc = score_arm(LG, LG_base_c, tok_ids_np, pairs)
                dose_flips[k] = sc['flip']
                dose_meds[k] = sc['median']
                print(f'-- dose K={k}: med {sc["median"]:.4f} flip {sc["flip"]:.3f}',
                      flush=True)
            seq = sorted(KS_DOSE)
            dose_result = dict(monotone=dose_monotone([dose_meds[k] for k in seq]),
                               flips=[dose_flips[k] for k in seq],
                               meds=[dose_meds[k] for k in seq],
                               ks=list(seq),
                               flip128=dose_flips[128],
                               window=w_best)
        vname = verdict_from(win_stats, dose_result, subspace_stats)
        transfer = {str(w): win_stats[w].get('transfer') for w in windows}
        body = report(vname, win_stats, dose_result, subspace_stats, transfer, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f"GATES: neuro_windows={body['gates']['neuro_windows']} "
              f"subspace_windows={body['gates']['subspace_windows']} "
              f"dose={'yes' if dose_result else 'no'}", flush=True)
        return body
    finally:
        model.close()
        gc.collect()


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
