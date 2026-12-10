# -*- coding: utf-8 -*-
"""P5e (Phase 3865): V-transport causal closure in the write band.

P5c (3861) blocked attention TO the asked span (remove) -> ATTENTION-BYPASS with
a 10x flip residue at L24. This round REPLACES (transport, not remove) the V
projection output at the asked-value span columns with the counterfactual
source's V output at the same span, keeping QK unchanged (V-only arm) or
replacing both (KV arm). If the write-band hypothesis holds (colour content
enters via attention V at L20-24), the answer logits must move toward the
counterfactual colour.
Verdicts (frozen): WRITE-THROUGH / WRITE-KV-ONLY / WRITE-NEUTRALIZED.
Prereg: COLOUR_P5E_GLM9_VTRANSPORT_PREREG_v1.md
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import unaided_colour_p5c_glm9_attn_face as P5C  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    gen_rows, prepare, forward_blocks, delta_flip, flip_rate, BATCH)

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5e_glm9_vtransport'
SEED = 38651
WINDOWS = (20, 24, 30)
SHAM = 38
N_BLOCKS = 40
ADJ_GATE = 3.0


# ---------- span machinery (P5c offset mapping) ----------

def ground_color_spans(prompts):
    """Sequence-coordinate token index lists of the grounding colour word."""
    tok = P5C.get_tok()
    out = []
    for p in prompts:
        sp = P5C.spans_for_row(p, 'color')
        out.append(list(sp['ground_color']))
    return out


def n_tokens(prompts):
    tok = P5C.get_tok()
    return [len(tok(p, add_special_tokens=False)['input_ids']) for p in prompts]


# ---------- GPU machinery ----------

def capture_v_kv(model, prompts, b, cols_by_row, n_toks):
    """Forward to block b (inclusive); capture v_/k_ at the span columns.
    Returns per-row arrays (L, kv_heads, head_dim) float32 for V and K."""
    t = model.t
    Vs, Ks = [], []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            chunk = prompts[st:st + BATCH]
            idx0 = list(range(st, st + len(chunk)))
            xb, ang, mask = prepare(model, chunk)
            xb = forward_blocks(model, xb, ang, mask, 0, b)
            with model.block(b) as layer:
                q_, k_, v_ = model.qkv(layer, xb, ang)
            width = int(xb.shape[1])
            for row, gi in enumerate(idx0):
                off = width - int(n_toks[gi])
                cols = [c + off for c in cols_by_row[gi] if c + off < width]
                Vs.append(v_[row][:, cols, :].float().cpu().numpy())
                Ks.append(k_[row][:, cols, :].float().cpu().numpy())
            print(f'capture[L{b}] packet {st // BATCH + 1}/'
                  f'{(len(prompts) + BATCH - 1) // BATCH}', flush=True)
    return Vs, Ks


def run_v_patch(model, prompts, b, cols_by_row, n_toks, V_src, K_src, mode,
                pairs, src_perm=None):
    """Replace span-column v (mode 'v') or v+k (mode 'kv') at block b with the
    captured source arrays; forward the rest; return last-position logits."""
    t = model.t
    LG = []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            chunk_idx = list(range(st, min(st + BATCH, len(prompts))))
            xb, ang, mask = prepare(model, [prompts[i] for i in chunk_idx])
            xb = forward_blocks(model, xb, ang, mask, 0, b)
            with model.block(b) as layer:
                q_, k_, v_ = model.qkv(layer, xb, ang)
                width = int(xb.shape[1])
                for row, gi in enumerate(chunk_idx):
                    srow = gi if src_perm is None else int(src_perm[gi])
                    off = width - int(n_toks[gi])
                    cols = [c + off for c in cols_by_row[gi] if c + off < width]
                    if not cols:
                        continue
                    cols_t = t.tensor(cols, device='cuda')
                    # captured arrays are (kv_heads, L, head_dim): direct copy
                    Lc = min(len(cols), V_src[srow].shape[1])
                    if mode in ('v', 'kv'):
                        sv = t.tensor(V_src[srow][:, :Lc], dtype=v_.dtype,
                                      device='cuda')
                        v_[row].index_copy_(1, cols_t[:Lc], sv)
                    if mode == 'kv':
                        sk = t.tensor(K_src[srow][:, :Lc], dtype=k_.dtype,
                                      device='cuda')
                        k_[row].index_copy_(1, cols_t[:Lc], sk)
                z = model.attention(layer, q_, k_, v_, mask).reshape_as(xb)
                p = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(p)
                hh = model.mlp_hidden(layer, h)
                xb = p + layer.mlp.down_proj(hh)
            xb = forward_blocks(model, xb, ang, mask, b + 1, N_BLOCKS)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'vpatch[{mode},L{b}] packet {st // BATCH + 1}/'
                  f'{(len(prompts) + BATCH - 1) // BATCH}', flush=True)
    return np.concatenate(LG, 0)


# ---------- scoring ----------

def score_arm(LG, LG_base_c, tok_ids_np, pairs):
    dfs, fls = [], []
    for row, pd in enumerate(pairs):
        lg = LG[row, tok_ids_np]
        dfs.append(delta_flip(lg, LG_base_c[pd['i']], pd['ci'], pd['cj']))
        fls.append(flip_rate(lg, pd['ci'], pd['cj']))
    return dict(median=round(float(np.median(dfs)), 6),
                sd=round(float(np.std(dfs, ddof=1)), 6),
                flip=round(float(np.mean(fls)), 6))


def gate_write(sc_V, sc_KV, sc_mism):
    """Frozen gate: adj of V-only vs mism, flip must exceed mism; same for KV."""
    adj_V = round((sc_V['median'] - sc_mism['median']) /
                  max(sc_mism['sd'], 1e-12), 3)
    adj_KV = round((sc_KV['median'] - sc_mism['median']) /
                   max(sc_mism['sd'], 1e-12), 3)
    pass_V = bool(adj_V >= ADJ_GATE and sc_V['flip'] > sc_mism['flip'])
    pass_KV = bool(adj_KV >= ADJ_GATE and sc_KV['flip'] > sc_mism['flip'])
    return pass_V, adj_V, pass_KV, adj_KV


def verdict_from(per_win):
    """Frozen decision tree over windows {20,24,30}."""
    wv, wk = per_win.get(20), per_win.get(24)
    for w in (wv, wk):
        if w and w['pass_V']:
            return 'WRITE-THROUGH'
    for w in (wv, wk):
        if w and w['pass_KV']:
            return 'WRITE-KV-ONLY'
    return 'WRITE-NEUTRALIZED'


def report(vname, per_win, sham, smoke):
    msgs = {
        'WRITE-THROUGH': ('WRITE-THROUGH（E2）：asked span 的 V 输出替换（QK 不变）把答案'
                          '推向反事实颜色——写入段确认：颜色内容经注意力 V 通道单向写入，'
                          'v5 三段机制的写入段获得直接因果证据。'),
        'WRITE-KV-ONLY': ('WRITE-KV-ONLY（E2）：V-only 不过门而 KV 联合过门——写入需要'
                          '键值协同，检索门控与内容绑定不可分，写入段假说修订。'),
        'WRITE-NEUTRALIZED': ('WRITE-NEUTRALIZED（E2）：L20/24 两臂均不过门——注意力 V '
                              '通道不是颜色内容载体，写入段假说被否定（v5 修订：写入经'
                              '更深处理或残差直连）。'),
    }
    return dict(verdict=vname, e_class='E2', msg=msgs[vname], smoke=smoke,
                phase=3865, prereg='COLOUR_P5E_GLM9_VTRANSPORT_PREREG_v1.md',
                per_win={str(k): v for k, v in per_win.items()},
                sham=sham)


# ---------- selftest ----------

def selftest():
    # 1) scoring regression (frozen values)
    lg = np.zeros(20); lg[3] = 5.0; lg[7] = 1.0
    lb = np.zeros(20); lb[3] = 2.0; lb[7] = 3.0
    d = delta_flip(lg, lb, 3, 7)
    assert abs(d - ((1.0 - 5.0) - (3.0 - 2.0))) < 1e-12
    assert flip_rate(np.eye(20)[7], 3, 7) == 1
    print('SELFTEST-1 scoring regression ok', flush=True)
    # 2) index_copy dim=1 column replacement semantics (CPU torch)
    import torch
    t = torch
    v = t.zeros(2, 3, 8, 4)                      # (n, kv_heads, width, head_dim)
    # captured source convention: (kv_heads, L, head_dim)
    sv = t.stack([t.full((3, 4), 7.0), t.full((3, 4), 9.0)])  # (L=2, h=3, d=4)
    sv = sv.permute(1, 0, 2)                     # -> (h=3, L=2, d=4)
    cols = t.tensor([2, 5])
    for row in range(2):
        v[row].index_copy_(1, cols, sv)
    # cols[k-th pos] <- sv[:, k, :]: col 2 <- 7, col 5 <- 9
    assert v[0, :, 2, :].eq(7.0).all() and v[0, :, 5, :].eq(9.0).all()
    assert v[1, :, 2, :].eq(7.0).all() and v[1, :, 5, :].eq(9.0).all()
    assert v[0, :, 0, :].eq(0.0).all() and v[0, :, 7, :].eq(0.0).all()
    print('SELFTEST-2 index_copy column semantics ok', flush=True)
    # 3) left-padding offset regression (P5c selftest-7 class)
    width, n_tok = 16, 10
    off = width - n_tok
    seq_cols = [4]
    assert seq_cols[0] + off == 10 and off == 6
    print('SELFTEST-3 pad-offset rule ok', flush=True)
    # 4) verdict tree (frozen branches)
    def W(pv, pk): return dict(pass_V=pv, pass_KV=pk)
    assert verdict_from({20: W(True, False)}) == 'WRITE-THROUGH'
    assert verdict_from({20: W(False, True), 24: W(True, True)}) == 'WRITE-THROUGH'
    assert verdict_from({20: W(False, True)}) == 'WRITE-KV-ONLY'
    assert verdict_from({20: W(False, False), 24: W(False, False)}) == \
        'WRITE-NEUTRALIZED'
    assert verdict_from({}) == 'WRITE-NEUTRALIZED'
    # gate numbers
    pv, av, pk, ak = gate_write(dict(median=1.0, flip=0.5),
                                dict(median=0.5, flip=0.4),
                                dict(median=0.0, sd=0.1, flip=0.05))
    assert pv and pk and av >= 3 and ak >= 3
    pv2, _, _, _ = gate_write(dict(median=0.2, flip=0.1),
                              dict(median=0.5, flip=0.4),
                              dict(median=0.0, sd=0.1, flip=0.05))
    assert not pv2
    print('SELFTEST-4 verdict tree ok', flush=True)
    # 5) span machinery on real tokenizer
    p = 'The kont is a black small metal object. Question: What color is the kont? Answer:'
    sp = P5C.spans_for_row(p, 'color')['ground_color']
    assert sp and all(isinstance(x, int) for x in sp)
    ids = P5C.get_tok().encode(p, add_special_tokens=False)
    assert all(0 <= c < len(ids) for c in sp)
    # material
    items, orig, src = gen_rows()
    assert len(orig) == 66 and len(src) == 198
    print('SELFTEST-5 span machinery + material ok', flush=True)
    print('P5E-SELFTEST-OK', flush=True)


# ---------- smoke / main ----------

def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = (30,) if smoke else WINDOWS          # smoke: lightest window only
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
        assert all(len(x) == 1 for x in tok_ids)
        tok_ids_np = np.array([x[0] for x in tok_ids])
        p_orig = [r['prompt'] for r in orig]
        p_src = [r['prompt'] for r in src]
        pairs = []
        for si, s in enumerate(src):
            i = next(j for j, r in enumerate(orig) if r['item_id'] == s['item_id'])
            pairs.append(dict(i=i, si=si, ci=s['ci'], cj=s['cj']))
        pC = [p_orig[pd['i']] for pd in pairs]

        cols_orig = ground_color_spans(pC)       # asked span on orig prompts
        cols_src = ground_color_spans(p_src)     # asked span on src prompts
        nt_C = n_tokens(pC)
        nt_S = n_tokens(p_src)
        rng = np.random.default_rng(SEED + 1)
        perm_global = rng.permutation(len(src))

        print('== base logits ==', flush=True)
        LG_base = []
        with model.t.no_grad():
            for st in range(0, len(pC), BATCH):
                xb, ang, mask = prepare(model, pC[st:st + BATCH])
                xb = forward_blocks(model, xb, ang, mask, 0, N_BLOCKS - 1)
                lg = model.model.lm_head(model.decoder.norm(xb))
                LG_base.append(lg[:, -1].detach().cpu().float().numpy())
        LG_base = np.concatenate(LG_base, 0)
        LG_base_c = LG_base[:, tok_ids_np]

        per_win = {}
        for w in windows:
            print(f'== window L{w} ==', flush=True)
            V_src, K_src = capture_v_kv(model, p_src, w, cols_src, nt_S)
            arms = {}
            LG = run_v_patch(model, pC, w, cols_orig, nt_C, V_src, K_src,
                             'v', pairs, src_perm=None)
            arms['V'] = score_arm(LG, LG_base_c, tok_ids_np, pairs)
            LG = run_v_patch(model, pC, w, cols_orig, nt_C, V_src, K_src,
                             'kv', pairs, src_perm=None)
            arms['KV'] = score_arm(LG, LG_base_c, tok_ids_np, pairs)
            LG = run_v_patch(model, pC, w, cols_orig, nt_C, V_src, K_src,
                             'v', pairs, src_perm=perm_global)
            arms['mism'] = score_arm(LG, LG_base_c, tok_ids_np, pairs)
            pV, aV, pK, aK = gate_write(arms['V'], arms['KV'], arms['mism'])
            per_win[w] = dict(pass_V=pV, adj_V=aV, pass_KV=pK, adj_KV=aK,
                              flip_V=arms['V']['flip'], flip_KV=arms['KV']['flip'],
                              flip_mism=arms['mism']['flip'],
                              med_V=arms['V']['median'], med_KV=arms['KV']['median'],
                              med_mism=arms['mism']['median'])
            print(f"L{w}: V med {arms['V']['median']:.3f} flip {arms['V']['flip']:.3f} "
                  f"adjV {aV} | KV flip {arms['KV']['flip']:.3f} adjK {aK} | "
                  f"mism flip {arms['mism']['flip']:.3f}", flush=True)

        sham = None
        if not smoke:
            print(f'== sham L{SHAM} (V@asked) ==', flush=True)
            V_src, K_src = capture_v_kv(model, p_src, SHAM, cols_src, nt_S)
            LG = run_v_patch(model, pC, SHAM, cols_orig, nt_C, V_src, K_src,
                             'v', pairs, src_perm=None)
            arms = score_arm(LG, LG_base_c, tok_ids_np, pairs)
            sham = dict(flip_V=arms['flip'], med_V=arms['median'])
            print(f"sham L{SHAM}: V flip {arms['flip']:.3f}", flush=True)

        vname = verdict_from(per_win)
        body = report(vname, per_win, sham, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f"GATES: V_pass={[w for w in per_win if per_win[w]['pass_V']]} "
              f"KV_pass={[w for w in per_win if per_win[w]['pass_KV']]}", flush=True)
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
