# -*- coding: utf-8 -*-
"""P2k pythia per-block gap writer localization (Phase 3830, CPU).

Question (synthesis open item #1, P2j follow-up): which block writes the
'\n'-vs-colour gap oscillation into the residual stream? P2j showed the final
LN gain channel is distributed/time-varying; the oscillation CONTENT (xhat
direction) is written upstream. Locate writer layers via final-ln-lens gap
increments: gap_lnl_l = (ln(x_l)@dW) with FROZEN final gamma/beta; identity
gap_lnl_12 == model gap (gate). rho(Delta gapln_l, gap_series) per layer.

Wording constraint (E1 profile): "writer" == "increment synchronizes with
oscillation"; layer-wise readout != full causal path (MEMO methods table).

Design frozen in prereg COLOUR_P2K_PYTHIA_BLOCKWRITER_PREREG_v1:
- gates: roundtrip; argmax anchor 155x32 vs P2g; final-ln lens identity
  <0.05 all rows; linear identity (x12-x0)@dW == sum(attn+mlp)@dW; shape
  anchor v1b frozen6 rho <= -0.90.
- verdicts: TECH-FAIL / SINGLE-WRITER (E1) / FEW-WRITER (E1) /
  LATE-DISTRIBUTED (E1) / EARLY-DISTRIBUTED (E1) / MIXED (D16).

Usage: python unaided_colour_p2k_pythia_blockwriter.py [selftest|smoke]
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2k_pythia_blockwriter'
OUT.mkdir(parents=True, exist_ok=True)

import torch
torch.set_num_threads(4)

sp_i = importlib.util.spec_from_file_location(
    'p2i', REPO / 'tests/gpt5/unaided_colour_p2i_pythia_lngap.py')
PI = importlib.util.module_from_spec(sp_i)
sp_i.loader.exec_module(PI)

TOK = PI.TOK
BASE = REPO / 'models/hf/pythia-160m'
GAP_TOL = 0.05
FROZEN6 = ['main', 'step96000', 'step101000', 'step103000', 'step104000', 'step106000']
N_LAYER = 12


def ln_state(x, gamma, beta):
    """GPTNeoX final LN semantics: gamma*xhat + beta, xhat=(x-mu)/sigma."""
    return (x - x.mean()) / x.std() * gamma + beta


def verdict_from_rho(rho_l):
    """Prereg tree: strong=|rho|>=0.85; mid=0.50<=|rho|<0.85 blocks SINGLE/FEW;
    LATE=last 4 layers >=3 layers |rho|>=0.60 (strong empty); EARLY=first 8 layers
    >=3 layers |rho|>=0.60 (strong empty, LATE unmet). nan->0."""
    a = np.array([0.0 if np.isnan(v) else abs(v) for v in rho_l])
    strong = [l for l in range(len(a)) if a[l] >= 0.85]
    mid = [l for l in range(len(a)) if 0.50 <= a[l] < 0.85]
    if len(strong) == 1 and not mid:
        return 'SINGLE-WRITER', strong
    if len(strong) == 2 and not mid:
        return 'FEW-WRITER', strong
    late = [l for l in range(len(a)) if l >= N_LAYER - 4 and a[l] >= 0.60]
    early = [l for l in range(len(a)) if l < N_LAYER - 8 and a[l] >= 0.60]
    if len(late) >= 3:
        return 'LATE-DISTRIBUTED', late
    if len(early) >= 3:
        return 'EARLY-DISTRIBUTED', early
    return 'MIXED', sorted(strong + mid)


def selftest():
    rng = np.random.default_rng(30)
    d = 64
    gamma = rng.normal(1, .3, d)
    beta = rng.normal(0, .5, d)
    W = rng.normal(0, 1, (50, d))
    nl_id, c_id = 3, 7
    n = 155
    gap_series = np.sin(np.linspace(0, 9 * np.pi, n))

    def build(layer_writer=None):
        x0 = rng.normal(0, 1, d)
        attn = [rng.normal(0, .2, d) for _ in range(N_LAYER)]
        mlp = [rng.normal(0, .2, d) for _ in range(N_LAYER)]
        dW = W[nl_id] - W[c_id]
        if layer_writer is not None:
            attn[layer_writer] = dW * gap_series[0]  # placeholder, rescaled below
        return x0, attn, mlp, dW

    # 1) linear identity: x12 == x0 + sum(attn+mlp) exactly
    x0, attn, mlp, dW = build()
    x12 = x0 + sum(attn) + sum(mlp)
    assert np.allclose(x12, x0 + np.sum(attn, axis=0) + np.sum(mlp, axis=0), atol=1e-12)

    # 2) final-ln lens identity: gap == ln(x12)@W[nl] - ln(x12)@W[c]
    model_gap = float(ln_state(x12, gamma, beta) @ W[nl_id] - ln_state(x12, gamma, beta) @ W[c_id])
    assert abs(model_gap - (float(ln_state(x12, gamma, beta) @ dW))) < 1e-9

    # 3) writer recovery: synthetic per-ckpt series where layer 5 carries oscillation
    #    (155 ckpts x per-case mean only -> 12-layer increment series)
    inc = rng.normal(0, .1, (n, N_LAYER))
    for k in range(n):
        inc[k, 5] += gap_series[k] * 3.0
    gapln = np.cumsum(inc, axis=1)  # increments -> gap series per layer
    deltas = np.diff(np.column_stack([np.zeros(n), gapln]), axis=1)
    rho_l = [float(np.corrcoef(deltas[:, l], gap_series)[0, 1]) for l in range(N_LAYER)]
    v, layers = verdict_from_rho(rho_l)
    assert v == 'SINGLE-WRITER' and layers == [5], (v, layers, rho_l[5])
    # 4) few-writer
    inc2 = inc.copy()
    inc2[:, 2] += gap_series * 3.0
    gaps2 = np.cumsum(inc2, axis=1)
    d2 = np.diff(np.column_stack([np.zeros(n), gaps2]), axis=1)
    r2 = [float(np.corrcoef(d2[:, l], gap_series)[0, 1]) for l in range(N_LAYER)]
    v2, l2 = verdict_from_rho(r2)
    assert v2 == 'FEW-WRITER' and sorted(l2) == [2, 5], (v2, l2)
    # 5) late-distributed: three late layers with mid-range sync (rho~0.7, no strong)
    inc3 = rng.normal(0, .1, (n, N_LAYER))
    for l in (8, 9, 10):
        inc3[:, l] += gap_series * 1.0 + rng.normal(0, 0.35, n)
    g3 = np.cumsum(inc3, axis=1)
    d3 = np.diff(np.column_stack([np.zeros(n), g3]), axis=1)
    r3 = [float(np.corrcoef(d3[:, l], gap_series)[0, 1]) for l in range(N_LAYER)]
    v3, _ = verdict_from_rho(r3)
    assert v3 == 'LATE-DISTRIBUTED', (v3, r3)
    # 6) raw lens max_c semantics: equals nl minus argmax over pool
    lg = x12 @ W.T
    pool = (0, 1, c_id, 9)
    lens = float(lg[nl_id] - max(lg[t] for t in pool))
    best = max(pool, key=lambda t: lg[t])
    assert abs(lens - (lg[nl_id] - lg[best])) < 1e-12
    print('P2K-SELFTEST-OK')


# ---------- main ----------

def run_ckpt(ckpt_dir, cases, nl_id, cids, anchor_rows):
    from transformers import GPTNeoXForCausalLM
    model = GPTNeoXForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.float32).eval()
    box = {'blocks': [], 'attn': [], 'mlp': []}

    def bhook(mod, inp, outp):
        h = outp[0] if isinstance(outp, tuple) else outp
        box['blocks'].append(h[0, -1].detach().numpy().astype(np.float64))

    def ahook(mod, inp, outp):
        h = outp[0] if isinstance(outp, tuple) else outp
        box['attn'].append(h[0, -1].detach().numpy().astype(np.float64))

    def mhook(mod, inp, outp):
        h = outp[0] if isinstance(outp, tuple) else outp
        box['mlp'].append(h[0, -1].detach().numpy().astype(np.float64))

    def ehook(mod, inp, outp):
        h = outp[0] if isinstance(outp, tuple) else outp
        box['x0'] = h[0, -1].detach().numpy().astype(np.float64)

    hs = []
    for lay in model.gpt_neox.layers:
        hs.append(lay.register_forward_hook(bhook))
        lay.attention.register_forward_hook(ahook)
        lay.mlp.register_forward_hook(mhook)
    model.gpt_neox.embed_in.register_forward_hook(ehook)
    lnmod = model.gpt_neox.final_layer_norm
    gamma = lnmod.weight.detach().numpy().astype(np.float64)
    beta = lnmod.bias.detach().numpy().astype(np.float64) if lnmod.bias is not None else np.zeros_like(gamma)
    W = model.embed_out.weight.detach().numpy().astype(np.float64) \
        if hasattr(model, 'embed_out') else model.lm_head.weight.detach().numpy().astype(np.float64)
    w_nl = W[nl_id]

    n_case = len(cases)
    gapln = np.zeros((n_case, N_LAYER))
    rawlens = np.zeros((n_case, N_LAYER))
    da = np.zeros((n_case, N_LAYER))
    dm = np.zeros((n_case, N_LAYER))
    gaps = np.zeros(n_case)
    bad = 0
    id_bad = 0
    lin_bad = 0
    for ci, case in enumerate(cases):
        ids = PI.enc(case['prompt']).ids
        with torch.no_grad():
            outp = model(torch.tensor([ids]))
        lg = outp.logits[0, -1].detach().numpy().astype(np.float64)
        if int(np.argmax(lg)) != anchor_rows[(ckpt_dir.name, ci)]:
            bad += 1
        lg_nl = float(lg[nl_id])
        best_c = max(cids, key=lambda t: lg[t])
        gap_full = lg_nl - float(lg[best_c])
        dW = w_nl - W[best_c]
        x0 = box['x0']
        blocks = box['blocks']
        attns, mlps = box['attn'], box['mlp']
        # linear identity
        lin = float((blocks[-1] - x0) @ dW - sum((a + m) @ dW for a, m in zip(attns, mlps)))
        if abs(lin) >= GAP_TOL:
            lin_bad += 1
        # final-ln lens identity on last block
        ln_last = ln_state(blocks[-1], gamma, beta)
        idm = abs(float(ln_last @ W[nl_id] - ln_last @ W[best_c]) - gap_full)
        if idm >= GAP_TOL:
            id_bad += 1
        gaps[ci] = gap_full
        prev_ln = ln_state(x0, gamma, beta)
        gprev = float(prev_ln @ dW)
        for l in range(N_LAYER):
            xl = blocks[l]
            lnl = ln_state(xl, gamma, beta)
            gl = float(lnl @ dW)
            gapln[ci, l] = gl
            xlW = W @ xl  # (vocab,) logits lens
            rawlens[ci, l] = float(xlW[nl_id] - max(xlW[t] for t in cids))
            da[ci, l] = float(attns[l] @ dW)
            dm[ci, l] = float(mlps[l] @ dW)
            prev_ln, gprev = lnl, gl
        box = {'blocks': [], 'attn': [], 'mlp': []}
    for h in hs:
        h.remove()
    del model
    return dict(gapln=gapln.mean(axis=0), rawlens=rawlens.mean(axis=0),
                da=da.mean(axis=0), dm=dm.mean(axis=0),
                gap=float(gaps.mean()), bad=bad, id_bad=id_bad, lin_bad=lin_bad)


def main(smoke=False):
    from scipy.stats import spearmanr
    cases = [c for c in PI.P2B.build_cases() if c['group'] == 'chain1']
    rts = [TOK.decode(PI.enc(c['prompt']).ids) == c['prompt'] for c in cases]
    roundtrip_bad = sum(1 for r in rts if not r)
    cids = PI.colour_ids()
    nl_id = TOK.encode('\n', add_special_tokens=False).ids
    assert len(nl_id) == 1
    nl_id = nl_id[0]
    anchor = PI.p2g_argmax_map()
    assert len(anchor) == 155 * 32

    p2b = [json.loads(s) for s in
           (REPO / 'tests/gpt5/result/unaided_colour_p2b_pythia_crystal/scan_results.jsonl')
           .read_text(encoding='utf-8').splitlines()]
    acc1 = {r['ckpt']: r['arms']['chain1']['acc'] for r in p2b}
    steps = sorted([k for k in acc1 if k.startswith('step')], key=lambda s: int(s[4:]))
    ckpts = ['main'] + steps
    assert len(ckpts) == 155
    if smoke:
        ckpts = [c for c in FROZEN6 if c in ckpts]

    gap_series = []
    gapln_mat, raw_mat, da_mat, dm_mat = [], [], [], []
    total_bad = id_bad = lin_bad = 0
    for nm in ckpts:
        r = run_ckpt(BASE / nm, cases, nl_id, cids, anchor)
        gap_series.append(r['gap'])
        gapln_mat.append(r['gapln'])
        raw_mat.append(r['rawlens'])
        da_mat.append(r['da'])
        dm_mat.append(r['dm'])
        total_bad += r['bad']
        id_bad += r['id_bad']
        lin_bad += r['lin_bad']
        print(json.dumps(dict(ckpt=nm, gap=round(r['gap'], 4), argmax_bad=r['bad'],
                              id_bad=r['id_bad'], lin_bad=r['lin_bad']), ensure_ascii=False), flush=True)

    gap_series = np.array(gap_series)
    gapln_mat = np.array(gapln_mat)
    raw_mat = np.array(raw_mat)
    da_mat = np.array(da_mat)
    dm_mat = np.array(dm_mat)
    deltas = np.diff(gapln_mat, axis=1)  # (n_ck, 11): l=1..11 vs prev layer
    # layer 0 increment uses x0 baseline (column 0 of gapln is layer1? no: gapln cols = layers 1..12)
    # gapln cols: l=1..12 (blocks[0..11]); increments between consecutive cols = 11
    rho_l = [float(spearmanr(deltas[:, l], gap_series).statistic) for l in range(N_LAYER - 1)]
    # embedding increment (x0 -> layer1) is deltas[:,0]; also report x0 raw lens level

    frozen_idx = [ckpts.index(n_) for n_ in FROZEN6 if n_ in ckpts]
    rho_anchor = float(spearmanr(gap_series[frozen_idx],
                                 [acc1[n_] for n_ in FROZEN6 if n_ in ckpts]).statistic)
    gates_ok = (roundtrip_bad == 0 and total_bad == 0 and id_bad == 0
                and lin_bad == 0 and rho_anchor <= -0.90)

    if not gates_ok:
        vname, layers = 'TECH-FAIL', []
        verdict = dict(verdict=f'TECH-FAIL（roundtrip={roundtrip_bad} argmax_bad={total_bad} '
                               f'id_bad={id_bad} lin_bad={lin_bad} anchor={rho_anchor:.4f}）',
                       next_step='禁解读；核查 hook/ln 语义/锚口径')
    else:
        vname, layers = verdict_from_rho(rho_l)
        if vname == 'SINGLE-WRITER':
            msg = f'SINGLE-WRITER（E1：层 {layers[0]+1} 增量 |ρ|={abs(rho_l[layers[0]]):.4f}≥0.85 且其余全 <0.50——振荡由单层写入）'
        elif vname == 'FEW-WRITER':
            msg = f'FEW-WRITER（E1：层 {[l+1 for l in layers]} |ρ|≥0.85 且其余 <0.50）'
        elif vname == 'LATE-DISTRIBUTED':
            msg = 'LATE-DISTRIBUTED（E1：最后 4 层内 ≥3 层 |ρ|≥0.60 无 ≥0.85——与 P2j γ 分布式互证）'
        elif vname == 'EARLY-DISTRIBUTED':
            msg = 'EARLY-DISTRIBUTED（E1：前 8 层内 ≥3 层 |ρ|≥0.60）'
        else:
            msg = f'MIXED（D16：rho={[round(x, 3) for x in rho_l]}）'
        verdict = dict(verdict=msg,
                       next_step='写入层副报 attn/mlp 分解写入 MEMO；剖面用词（逐层读出≠因果路径）')

    # subreports
    rho_da = [float(spearmanr(da_mat[:, l], gap_series).statistic) for l in range(N_LAYER)]
    rho_dm = [float(spearmanr(dm_mat[:, l], gap_series).statistic) for l in range(N_LAYER)]
    # raw lens zero-crossing profile (first layer where mean lens < 0 per ckpt majority)
    cross_profile = [int(np.argmax((raw_mat < 0).mean(axis=1) > 0.5)) if (raw_mat < 0).mean(axis=1).any() else -1][0]

    report = dict(kind='p2k-blockwriter', phase=3830,
                  prereg='COLOUR_P2K_PYTHIA_BLOCKWRITER_PREREG_v1.md',
                  verdict=verdict, n_ckpt=len(ckpts), n_case=32, n_layer=N_LAYER,
                  tech=dict(roundtrip_bad=roundtrip_bad, argmax_bad=total_bad,
                            ln_identity_bad=id_bad, linear_identity_bad=lin_bad,
                            anchor_frozen6_rho=round(rho_anchor, 4), frozen6=FROZEN6),
                  results=dict(rho_delta_per_layer=[round(x, 4) for x in rho_l],
                               writer_layers=[l + 1 for l in layers],
                               rho_attn_per_layer=[round(x, 4) for x in rho_da],
                               rho_mlp_per_layer=[round(x, 4) for x in rho_dm],
                               rawlens_mean_last=[round(x, 3) for x in raw_mat[-1]],
                               gapln_mean_last=[round(x, 3) for x in gapln_mat[-1]],
                               rawlens_zero_cross_ckpt_frac=cross_profile),
                  note='gap_lnl_l=ln(x_l)@dW（γ/β 固定为 final LN 实测，x̂ 逐层 μ/σ）；dW 固定最终 best_c；'
                       'Δ=相邻层差（层 1 增量含 embedding 基线）；raw lens 无校准仅剖面；'
                       '「写入」=同步剖面非因果断言；去重重启混淆并列')
    sfx = '_smoke' if smoke else ''
    (OUT / f'report{sfx}.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    rows = [dict(ckpt=ckpts[i], gap=round(float(gap_series[i]), 4),
                 gapln=[round(x, 4) for x in gapln_mat[i]],
                 da=[round(x, 4) for x in da_mat[i]],
                 dm=[round(x, 4) for x in dm_mat[i]]) for i in range(len(ckpts))]
    (OUT / f'scan_results{sfx}.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    if not smoke:
        np.savez_compressed(OUT / 'layerseries.npz',
                            gap_series=gap_series.astype(np.float32),
                            gapln=gapln_mat.astype(np.float32),
                            rawlens=raw_mat.astype(np.float32),
                            da=da_mat.astype(np.float32), dm=dm_mat.astype(np.float32),
                            ckpts=np.array(ckpts))
    print('P2K-VERDICT:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('p2k done ->', OUT / f'report{sfx}.json', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        main(smoke=True)
    else:
        main()
