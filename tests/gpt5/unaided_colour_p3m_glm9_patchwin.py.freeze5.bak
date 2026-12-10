# -*- coding: utf-8 -*-
"""P3m (3855): patch window scan on GLM-9B — locate the behaviour-carrying window.

Prereg: research/glm5/docs/COLOUR_P3M_GLM9_PATCHWIN_PREREG_v1.md
- Pass A: 66 colour-ask originals, ONE full forward capturing last-position
  states at windows W=(20,24,30,36,38) + final logits (shared baseline).
- Pass B: per window, 198 counterfactual sources -> state at that window.
- Pass C: per window x condition (color@1.0, mism@1.0, rand@1.0): blocks 0..b on
  originals, patch last state with alpha * V_b V_b^T (h_src - h_orig), b+1..39.
- Stage 1 gate per window: adj >= 3, gain >= 0.5, flip_color > controls.
- Stage 2 (pre-registered): if any window passes, run dose alpha {0.5, 2.0} at
  the max-adj window -> CARRYING-WINDOW-L{b}; else GRADIENT-NO-GATE or
  INSULATED-ALL-WINDOWS.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'tests' / 'glm5')]
from kv_bf_glm9 import Engine  # noqa: E402

COLORS = ['black', 'white', 'red', 'green', 'blue', 'yellow', 'purple',
          'orange', 'brown', 'pink', 'gray']
NOUNS = ['kont', 'dax', 'morp', 'velk', 'plim', 'quor', 'stel', 'vane', 'kriv', 'zolm']
SIZES = ['small', 'medium', 'large']
TEXTURES = ['metal', 'wood']
WINDOWS = (20, 24, 30, 36, 38)
SMOKE_WINDOWS = (20, 38)
K_PRIMES = (1, 4, 7)
GAIN_GATE = 0.5
ADJ_GATE = 3.0
GRAD_RATIO = 2.0
BATCH = 12
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3m_glm9_patchwin'
SEED = 38550


def gen_rows():
    """66 colour-ask rows + 198 counterfactual source rows (P3l/P3i v2 wording)."""
    items = []
    for ci, col in enumerate(COLORS):
        for sz in SIZES:
            for tx in TEXTURES:
                noun = NOUNS[(ci * 6 + SIZES.index(sz) * 2 + TEXTURES.index(tx)) % len(NOUNS)]
                items.append(dict(ci=ci, color=col, size=sz, texture=tx, noun=noun,
                                  item_id=f'{col}-{sz}-{tx}-{noun}'))
    assert len(items) == 66
    orig, src = [], []
    for it in items:
        ground = (f"The {it['noun']} is a {it['color']} {it['size']} "
                  f"{it['texture']} object.")
        orig.append(dict(item_id=it['item_id'], ci=it['ci'],
                         prompt=ground + ' Question: What color is the '
                         f"{it['noun']}? Answer:"))
        for kp in K_PRIMES:
            cj = (it['ci'] + kp) % 11
            g2 = (f"The {it['noun']} is a {COLORS[cj]} {it['size']} "
                  f"{it['texture']} object.")
            src.append(dict(item_id=it['item_id'], ci=it['ci'], cj=cj,
                            prompt=g2 + ' Question: What color is the '
                            f"{it['noun']}? Answer:"))
    return items, orig, src


# ---------- pure machinery (selftestable; P3l reuse) ----------

def colour_space(H_orig, ci, classes=None):
    """V (d, k): right singular vectors of arm-centred colour centroids."""
    X = np.asarray(H_orig, dtype=np.float64)
    classes = sorted(set(classes)) if classes is not None else list(range(11))
    C = np.stack([X[np.asarray(ci) == j].mean(axis=0) for j in classes])
    assert np.isfinite(C).all()
    C -= C.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(C, full_matrices=False)
    k = min(10, len(classes) - 1)
    return Vt[:k].T.copy()


def patch_state(h_orig, h_src, V, alpha):
    delta = h_src - h_orig
    return h_orig + alpha * (V @ (V.T @ delta))


def delta_flip(logits_p, logits_b, ci, cj):
    return float((logits_p[cj] - logits_p[ci]) - (logits_b[cj] - logits_b[ci]))


def flip_rate(logits, ci, cj):
    return int(int(np.argmax(logits)) == cj)


def dose_monotone(meds):
    m = np.asarray(meds, dtype=float)
    if m[0] <= 0:
        return False
    return bool(np.all(np.diff(m) >= -1e-12) and m[-1] / m[0] >= 1.5)


def scan_gate(med_color, med_rand, sd_rand, flip_color, flip_mism):
    """Stage-1 per-window gate (prereg section 2)."""
    adj = (med_color - med_rand) / max(sd_rand, 1e-12)
    gain = med_color - med_rand
    passed = bool(adj >= ADJ_GATE and gain >= GAIN_GATE
                  and flip_color > max(flip_mism, 0.0))
    return passed, round(adj, 3), round(gain, 4)


def scan_verdict(win_stats, dose_result=None):
    """Three-branch scan verdict from {w: dict(adj, gain, flip_color, flip_ctrl)}."""
    passed = {w: s for w, s in win_stats.items() if s['passed']}
    if passed and dose_result is not None:
        w_best = max(passed, key=lambda w: passed[w]['adj'])
        if dose_result['monotone'] and dose_result['flip1'] > dose_result['flip_ctrl']:
            return f'CARRYING-WINDOW-L{w_best}'
        return 'LOGIT-CARRY-ONLY'
    if not passed:
        g20, g38 = win_stats[WINDOWS[0]]['gain'], win_stats[WINDOWS[-1]]['gain']
        seq = [win_stats[w]['gain'] for w in WINDOWS]
        if (g38 >= GRAD_RATIO * max(g20, 1e-12)
                and all(seq[i + 1] >= seq[i] - 1e-12 for i in range(len(seq) - 1))):
            return 'GRADIENT-NO-GATE'
        return 'INSULATED-ALL-WINDOWS'
    return 'LOGIT-CARRY-ONLY'      # passed Stage 1 but no dose yet (defensive)


def selftest():
    rng = np.random.default_rng(SEED)
    d = 64
    # 1) P3l machine regression: patch idempotent, delta_flip exact, dose
    Q = np.linalg.qr(rng.normal(size=(d, 10)))[0]
    h0, h1 = rng.normal(size=d), rng.normal(size=d)
    hp = patch_state(h0, h1, Q, 1.0)
    assert np.abs(hp - (h0 + Q @ (Q.T @ (h1 - h0)))).max() < 1e-12
    assert np.abs(patch_state(hp, h1, Q, 1.0) - hp).max() < 1e-12
    lb = np.zeros(11); lb[3] = 0.5
    lp = lb.copy(); lp[3] += 2.0; lp[1] -= 1.0
    assert abs(delta_flip(lp, lb, 1, 3) - 3.0) < 1e-9
    assert flip_rate(lp, 1, 3) == 1
    assert dose_monotone([0.2, 0.5, 1.2]) and not dose_monotone([0.2, 0.1, 1.2])
    # 2) scan_gate arithmetic
    passed, adj, gain = scan_gate(1.0, 0.0, 0.1, 1, 0)
    assert passed and adj == 10.0 and gain == 1.0
    passed2, _, _ = scan_gate(0.3, 0.0, 0.1, 0, 0)
    assert not passed2                      # adj=3.0 passes but gain 0.3 < 0.5
    passed3, _, _ = scan_gate(1.0, 0.0, 0.5, 0, 0)
    assert not passed3                      # adj=2 < 3
    # 3) scan_verdict three branches
    ws_pass = {w: dict(passed=(w == 38), adj=(30.0 if w == 38 else 1.0),
                       gain=(1.0 if w == 38 else 0.1),
                       flip_color=(1 if w == 38 else 0), flip_ctrl=0)
               for w in WINDOWS}
    dose_ok = dict(monotone=True, flip1=1, flip_ctrl=0)
    assert scan_verdict(ws_pass, dose_ok) == 'CARRYING-WINDOW-L38'
    dose_bad = dict(monotone=False, flip1=1, flip_ctrl=0)
    assert scan_verdict(ws_pass, dose_bad) == 'LOGIT-CARRY-ONLY'
    ws_flat = {w: dict(passed=False, adj=1.0, gain=0.03, flip_color=0, flip_ctrl=0)
               for w in WINDOWS}
    assert scan_verdict(ws_flat) == 'INSULATED-ALL-WINDOWS'
    ws_grad = {w: dict(passed=False, adj=1.0, gain=g, flip_color=0, flip_ctrl=0)
               for w, g in zip(WINDOWS, (0.02, 0.05, 0.10, 0.20, 0.41))}
    assert scan_verdict(ws_grad) == 'GRADIENT-NO-GATE'
    # gradient needs monotone rise AND ratio >= 2: flat small gains fail
    ws_micro = {w: dict(passed=False, adj=1.0, gain=0.03, flip_color=0, flip_ctrl=0)
                for w in WINDOWS}
    ws_micro[WINDOWS[0]]['gain'] = 0.02
    assert scan_verdict(ws_micro) == 'INSULATED-ALL-WINDOWS'
    # 4) windows capture bookkeeping: per-window V and deltas keep shapes
    H = rng.normal(size=(6, d))
    ci = [0, 1, 2, 0, 1, 2]
    V = colour_space(H, ci, classes=ci)
    assert V.shape == (d, 2)                # 3 classes -> k = min(10, 2)
    hv = patch_state(H[0], H[3], V, 1.0)
    assert hv.shape == (d,)
    # 5) material: 198 pairs, offsets cover K_PRIMES, windows sorted
    items, orig, src = gen_rows()
    assert len(src) == 198 and all(s['cj'] != s['ci'] for s in src)
    assert WINDOWS == tuple(sorted(WINDOWS)) and WINDOWS[-1] < 40
    print('SELFTEST 5/5 PASSED', flush=True)


# ---------- GPU passes ----------

def encode_batch(model, prompts):
    ids_list = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in ids_list]
    width = ((max(widths) + 7) // 8) * 8
    n = len(prompts)
    t = model.t
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long, device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(ids_list):
        m = len(x)
        ids[i, -m:] = t.tensor(x, device='cuda')
        vb[i, -m:] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask


def forward_blocks(model, xb, ang, mask, b0, b1):
    for b in range(b0, b1):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask).reshape_as(xb)
            p = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(p)
            hh = model.mlp_hidden(layer, h)
            xb = p + layer.mlp.down_proj(hh)
    return xb


def prepare(model, prompts):
    ids, vb, pos, mask = encode_batch(model, prompts)
    x0 = model.decoder.embed_tokens(ids)
    ang = model.rope(x0.cuda(), pos)
    return x0.cuda(), ang, mask


def run_full_capture(model, prompts, windows):
    """One full forward; captures last-position states after each window block
    plus final logits. Returns (H_by_win: {w: (n, d) fp32 cpu}, LG (n, vocab))."""
    t = model.t
    Hs = {w: [] for w in windows}
    LG = []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            for b in range(40):
                xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                if b in windows:
                    Hs[b].append(xb[:, -1].float().cpu().numpy())
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'full packet {st // BATCH + 1}/{(len(prompts) + BATCH - 1) // BATCH}',
                  flush=True)
    return {w: np.concatenate(v, 0) for w, v in Hs.items()}, np.concatenate(LG, 0)


def forward_states_upto(model, prompts, b_last):
    """Blocks 0..b_last inclusive; returns last-position states (cpu fp32)."""
    H = []
    with model.t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            xb = forward_blocks(model, xb, ang, mask, 0, b_last + 1)
            H.append(xb[:, -1].float().cpu().numpy())
            print(f'src[L{b_last}] packet {st // BATCH + 1}/'
                  f'{(len(prompts) + BATCH - 1) // BATCH}', flush=True)
    return np.concatenate(H, 0)


def run_patch_at(model, prompts, H_orig_w, deltas, alpha, pairs, b_last):
    """Blocks 0..b_last on originals, patch last state, b_last+1..39 -> logits."""
    LG = []
    with model.t.no_grad():
        for st in range(0, len(prompts), BATCH):
            chunk_idx = list(range(st, min(st + BATCH, len(prompts))))
            xb, ang, mask = prepare(model, [prompts[i] for i in chunk_idx])
            xb = forward_blocks(model, xb, ang, mask, 0, b_last + 1)
            for row, gi in enumerate(chunk_idx):
                pd = pairs[gi]
                h0 = model.t.tensor(H_orig_w[pd['i']], dtype=xb.dtype, device='cuda')
                dv = model.t.tensor(np.asarray(deltas[gi], dtype=np.float32),
                                    dtype=xb.dtype, device='cuda')
                xb[row, -1] = h0 + alpha * dv
            xb = forward_blocks(model, xb, ang, mask, b_last + 1, 40)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'patch[L{b_last}] packet {st // BATCH + 1}/'
                  f'{(len(prompts) + BATCH - 1) // BATCH}', flush=True)
    return np.concatenate(LG, 0)


# ---------- main ----------

def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    items, orig, src = gen_rows()
    if smoke:
        keep = {orig[i]['item_id'] for i in (0, 23, 45)}
        orig = [r for r in orig if r['item_id'] in keep]
        src = [r for r in src if r['item_id'] in keep]
    model = Engine()
    try:
        tok_ids = [model.tok.encode(' ' + w, add_special_tokens=False) for w in COLORS]
        assert all(len(x) == 1 for x in tok_ids), tok_ids
        tok_ids_np = np.array([x[0] for x in tok_ids])
        for r in orig[::max(1, len(orig) // 4)]:
            back = model.tok.decode(model.tok.encode(r['prompt'], add_special_tokens=False),
                                    skip_special_tokens=True)
            assert back == r['prompt']
        p_orig = [r['prompt'] for r in orig]
        p_src = [r['prompt'] for r in src]

        print('== Pass A: originals (capture', windows, ') ==', flush=True)
        H_win, LG_base = run_full_capture(model, p_orig, windows)
        ci_all = [r['ci'] for r in orig]
        pairs = []
        for si, s in enumerate(src):
            i = next(j for j, r in enumerate(orig) if r['item_id'] == s['item_id'])
            pairs.append(dict(i=i, si=si, ci=s['ci'], cj=s['cj']))
        pC = [p_orig[pd['i']] for pd in pairs]

        rng = np.random.default_rng(SEED + 1)
        win_stats, raw = {}, {}
        LG_base_c = LG_base[:, tok_ids_np]
        for w in windows:
            print(f'== window L{w}: sources ==', flush=True)
            H_src_w = forward_states_upto(model, p_src, w)
            V = colour_space(H_win[w], ci_all, classes=ci_all)
            V_rand = np.linalg.qr(rng.normal(size=(V.shape[0], V.shape[1])))[0]
            perm = rng.permutation(len(src))
            D_color, D_rand, D_mism = [], [], []
            for pd in pairs:
                h0 = H_win[w][pd['i']]
                h1 = H_src_w[pd['si']]
                D_color.append(V @ (V.T @ (h1 - h0)))
                D_rand.append(V_rand @ (V_rand.T @ (h1 - h0)))
                h1m = H_src_w[perm[pd['si']]]
                D_mism.append(V @ (V.T @ (h1m - h0)))
            conds = [('color', D_color, (1.0,)),
                     ('rand', D_rand, (1.0,)),
                     ('mism', D_mism, (1.0,))]
            if smoke:
                conds = [('color', D_color, (1.0,)), ('rand', D_rand, (1.0,))]
            cond_names = tuple(n for n, _, _ in conds)
            for name, deltas, alphas in conds:
                for alpha in alphas:
                    LG = run_patch_at(model, pC, H_win[w], deltas, alpha, pairs, w)
                    key = f'L{w}:{name}@{alpha}'
                    raw[key] = LG[:, tok_ids_np]
                    print(f'-- {key} done', flush=True)
            # score this window
            def score(key):
                dfs, fls = [], []
                for row, pd in enumerate(pairs):
                    dfs.append(delta_flip(raw[key][row], LG_base_c[pd['i']],
                                          pd['ci'], pd['cj']))
                    fls.append(flip_rate(raw[key][row], pd['ci'], pd['cj']))
                return dict(median=float(np.median(dfs)),
                            sd=float(np.std(dfs, ddof=1)), flip=float(np.mean(fls)),
                            dfs=dfs)
            sc = {n: score(f'L{w}:{n}@1.0') for n in cond_names}
            flip_mism = sc['mism']['flip'] if 'mism' in sc else 0.0
            passed, adj, gain = scan_gate(sc['color']['median'], sc['rand']['median'],
                                          sc['rand']['sd'], sc['color']['flip'],
                                          flip_mism)
            win_stats[w] = dict(passed=passed, adj=adj, gain=gain,
                                flip_color=sc['color']['flip'],
                                flip_ctrl=max(flip_mism, sc['rand']['flip']))
            print(f'window L{w}: med {sc["color"]["median"]:.4f} adj {adj} '
                  f'gain {gain:.4f} flip_c {sc["color"]["flip"]:.3f} '
                  f'passed {passed}', flush=True)

        # ---- Stage 2 (pre-registered) ----
        dose_result = None
        passed_wins = [w for w in windows if win_stats[w]['passed']]
        if passed_wins:
            w_best = max(passed_wins, key=lambda w: win_stats[w]['adj'])
            print(f'== Stage 2: dose at L{w_best} ==', flush=True)
            H_src_w = forward_states_upto(model, p_src, w_best)
            V = colour_space(H_win[w_best], ci_all, classes=ci_all)
            D_color = [V @ (V.T @ (H_src_w[pd['si']] - H_win[w_best][pd['i']]))
                       for pd in pairs]
            dose_meds = {1.0: win_stats[w_best]['gain']}
            dose_flips = {1.0: win_stats[w_best]['flip_color']}
            for alpha in (0.5, 2.0):
                LG = run_patch_at(model, pC, H_win[w_best], D_color, alpha, pairs, w_best)
                dfs, fls = [], []
                for row, pd in enumerate(pairs):
                    dfs.append(delta_flip(LG[row, tok_ids_np], LG_base_c[pd['i']],
                                          pd['ci'], pd['cj']))
                    fls.append(flip_rate(LG[row, tok_ids_np], pd['ci'], pd['cj']))
                dose_meds[alpha] = float(np.median(dfs))
                dose_flips[alpha] = float(np.mean(fls))
                print(f'-- dose L{w_best} a={alpha} med {dose_meds[alpha]:.4f} '
                      f'flip {dose_flips[alpha]:.3f}', flush=True)
            seq_a = (0.5, 1.0, 2.0)
            dose_result = dict(monotone=dose_monotone([dose_meds[a] for a in seq_a]),
                               flip1=dose_flips[1.0],
                               flip_ctrl=win_stats[w_best]['flip_ctrl'],
                               meds=[dose_meds[a] for a in seq_a],
                               flips=[dose_flips[a] for a in seq_a],
                               window=w_best)

        verdict = scan_verdict(win_stats, dose_result)
        msgs = {'CARRYING-WINDOW': '行为承载窗定位成功（E2）——发射层特异映射因果面成立。',
                'LOGIT-CARRY-ONLY': 'Stage1 过门但剂量/翻转不完整（E2）。',
                'GRADIENT-NO-GATE': '承载随深度渐增但不达门（D16 如实）。',
                'INSULATED-ALL-WINDOWS': '全窗单子空间 patch 无力（E2）——需多子空间联合。'}
        msg_key = 'CARRYING-WINDOW' if verdict.startswith('CARRYING-WINDOW') else verdict
        report = {'verdict': verdict, 'e_class': 'E2', 'phase': 3855,
                  'prereg': 'COLOUR_P3M_GLM9_PATCHWIN_PREREG_v1.md',
                  'windows': list(windows),
                  'win_stats': {str(w): win_stats[w] for w in windows},
                  'dose_result': (None if dose_result is None else
                                  {k: v for k, v in dose_result.items()
                                   if k in ('monotone', 'flip1', 'flip_ctrl',
                                            'meds', 'flips', 'window')}),
                  'msg': msgs[msg_key]}
        (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                         encoding='utf-8')
        keys = sorted(raw.keys())
        np.save(OUT / 'delta_flip.npy',
                np.array([keys, [raw[k] for k in keys]], dtype=object),
                allow_pickle=True)
        print('VERDICT:', verdict, flush=True)
    finally:
        del model
        import torch
        torch.cuda.empty_cache()


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        main(smoke=True)
    else:
        main()
