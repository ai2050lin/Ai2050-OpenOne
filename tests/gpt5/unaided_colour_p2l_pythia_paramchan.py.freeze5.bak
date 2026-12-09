# -*- coding: utf-8 -*-
"""P2l pythia parameter-channel counterfactual decomposition (Phase 3831, CPU).

Question (P2i/j/k triangle closure): how much of the '\n'-vs-colour gap
oscillation is carried by PARAMETER evolution (gamma/beta/W_U) vs ACTIVATION
evolution (xhat)? Counterfactual series with one side frozen at main ckpt:
  gapA[k] = (gamma[k]*xhat_main + beta[k]) @ dW_main   (params evolve, act frozen)
  gapB[k] = (gamma_main*xhat_k + beta_main) @ dW_main  (act evolves, params frozen)
rho(gapA, gap_full), rho(gapB, gap_full) over 155 ckpts.

Design frozen in prereg COLOUR_P2L_PYTHIA_PARAMCHAN_PREREG_v1:
- gates: roundtrip; argmax anchor 155x32 vs P2g; main identity (A/B at main
  == model gap <0.05 per case); frozen6 shape anchor <= -0.90.
- verdicts: TECH-FAIL / PARAM-CARRIES (E1) / ACT-CARRIES (E1) /
  CO-DRIVEN (D16) / MIXED (D16).
- subreports: gamma adjacent-step change-rate spikes vs P2b 24 valleys;
  norm-evolution rhos (gamma / W_U[nl] / dW_main).

Usage: python unaided_colour_p2l_pythia_paramchan.py [selftest|smoke]
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2l_pythia_paramchan'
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


def ln_apply(x, gamma, beta):
    return (x - x.mean()) / x.std() * gamma + beta


def counterfactuals(x_main, xs, gammas, betas, dW_main):
    """gapA/gapB sequences. x_main (n_case,d); xs list of (n_case,d);
    gammas/betas list of (d,); dW_main (n_case,d). Returns A, B (n_ck,) means."""
    xh_main = np.stack([(x - x.mean()) / x.std() for x in x_main])
    A, B = [], []
    g0 = gammas[0]
    b0 = betas[0]
    for k in range(len(gammas)):
        a = np.sum((gammas[k] * xh_main + betas[k]) * dW_main, axis=1)
        xh_k = np.stack([(x - x.mean()) / x.std() for x in xs[k]])
        b = np.sum((g0 * xh_k + b0) * dW_main, axis=1)
        A.append(float(a.mean()))
        B.append(float(b.mean()))
    return np.array(A), np.array(B)


def gamma_spikes(gammas, mult=5.0):
    """adjacent relative change rate; spikes = > mult * median. Returns (rates, spike_idx)."""
    G = np.stack(gammas)
    rates = np.linalg.norm(np.diff(G, axis=0), axis=1) / np.linalg.norm(G[:-1], axis=1)
    med = float(np.median(rates))
    idx = [int(i) for i in np.where(rates > mult * med)[0]]
    return rates, idx


def verdict_from_rho(rho_a, rho_b):
    """Prereg tree. nan->0."""
    ra = 0.0 if np.isnan(rho_a) else rho_a
    rb = 0.0 if np.isnan(rho_b) else rho_b
    if ra >= 0.70 and rb < 0.50:
        return 'PARAM-CARRIES'
    if rb >= 0.70 and ra < 0.50:
        return 'ACT-CARRIES'
    if ra >= 0.50 and rb >= 0.50:
        return 'CO-DRIVEN'
    return 'MIXED'


def selftest():
    rng = np.random.default_rng(31)
    nc, d, nk = 8, 32, 40
    gap = np.sin(np.linspace(0, 7 * np.pi, nk))
    x_main = rng.normal(0, 1, (nc, d))
    dW = rng.normal(0, 1, (nc, d))
    g0 = rng.normal(1, .2, d)
    b0 = rng.normal(0, .3, d)
    gammas = [g0 + gap[k] * dW.mean(axis=0) * 0.5 for k in range(nk)]  # gamma carries osc
    betas = [b0 for _ in range(nk)]
    xs = [x_main + rng.normal(0, .05, (nc, d)) for _ in range(nk)]     # act ~frozen
    A, B = counterfactuals(x_main, xs, gammas, betas, dW)
    def full_seq(gams, xss, bts):
        out = []
        for k in range(nk):
            xh = np.stack([(x - x.mean()) / x.std() for x in xss[k]])
            out.append(float(np.sum((gams[k] * xh + bts[k]) * dW, axis=1).mean()))
        return np.array(out)

    full = full_seq(gammas, xs, betas)
    from scipy.stats import spearmanr
    ra = float(spearmanr(A, full).statistic)
    rb = float(spearmanr(B, full).statistic)
    # 1) param-carries synthetic: gapA tracks oscillation (>= prereg gate 0.70)
    assert ra > 0.70, ra
    # 2) frozen act -> A still oscillates; frozen params -> B flat
    assert rb < 0.5, rb
    assert verdict_from_rho(ra, rb) == 'PARAM-CARRIES'
    # 3) act-carries synthetic
    gammas2 = [g0 for _ in range(nk)]
    xs2 = [x_main + gap[k] * 0.5 * dW for k in range(nk)]
    A2, B2 = counterfactuals(x_main, xs2, gammas2, betas, dW)
    full2 = full_seq(gammas2, xs2, betas)
    rb2 = float(spearmanr(B2, full2).statistic)
    ra2 = float(spearmanr(A2, full2).statistic)
    assert rb2 > 0.70 and verdict_from_rho(ra2, rb2) == 'ACT-CARRIES', (ra2, rb2)
    # 4) gamma spike detection: linear drift + single large jump at k=30
    gammas3 = [g0 + 0.02 * k * np.ones(d) for k in range(nk)]
    gammas3[30] = gammas3[30] + 5.0 * dW.mean(axis=0)
    rates, idx = gamma_spikes(gammas3)
    assert 29 in idx and len(idx) <= 3, (idx,)
    # 5) co-driven branch
    assert verdict_from_rho(0.6, 0.6) == 'CO-DRIVEN'
    assert verdict_from_rho(0.3, 0.3) == 'MIXED'
    # 6) ln_apply identity
    x = rng.normal(0, 2, d)
    assert np.allclose(ln_apply(x, np.ones(d), np.zeros(d)), (x - x.mean()) / x.std(), atol=1e-12)
    print('P2L-SELFTEST-OK')


def run_ckpt(ckpt_dir, cases, nl_id, cids, anchor_rows):
    from transformers import GPTNeoXForCausalLM
    model = GPTNeoXForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.float32).eval()
    box = {}
    def hook(mod, inp, outp):
        h = outp[0] if isinstance(outp, tuple) else outp
        box['x'] = h[0, -1].detach().numpy().astype(np.float64)
    model.gpt_neox.layers[-1].register_forward_hook(hook)
    lnmod = model.gpt_neox.final_layer_norm
    gamma = lnmod.weight.detach().numpy().astype(np.float64)
    beta = lnmod.bias.detach().numpy().astype(np.float64) if lnmod.bias is not None else np.zeros_like(gamma)
    W = model.embed_out.weight.detach().numpy().astype(np.float64) \
        if hasattr(model, 'embed_out') else model.lm_head.weight.detach().numpy().astype(np.float64)
    n_case = len(cases)
    X = np.zeros((n_case, gamma.shape[0]))
    gaps = np.zeros(n_case)
    best_cs, bad = [], 0
    for ci, case in enumerate(cases):
        ids = PI.enc(case['prompt']).ids
        with torch.no_grad():
            outp = model(torch.tensor([ids]))
        lg = outp.logits[0, -1].detach().numpy().astype(np.float64)
        if int(np.argmax(lg)) != anchor_rows[(ckpt_dir.name, ci)]:
            bad += 1
        best_c = max(cids, key=lambda t: lg[t])
        gaps[ci] = float(lg[nl_id]) - float(lg[best_c])
        X[ci] = box['x']
        best_cs.append(best_c)
        del box['x']
    del model
    return gamma, beta, W, best_cs, X, gaps, bad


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

    xs, gammas, betas, gnorms, wnl_norms = [], [], [], [], []
    gap_full, best_main = [], None
    total_bad = 0
    main_pack = None
    for k, nm in enumerate(ckpts):
        gamma, beta, W, best_cs, X, gaps, bad = run_ckpt(BASE / nm, cases, nl_id, cids, anchor)
        total_bad += bad
        xs.append(X)
        gammas.append(gamma)
        betas.append(beta)
        gnorms.append(float(np.linalg.norm(gamma)))
        wnl_norms.append(float(np.linalg.norm(W[nl_id])))
        gap_full.append(float(gaps.mean()))
        if nm == 'main':
            dW_main = W[nl_id][None, :] - W[best_cs]  # per-case (n_case, d)
            main_pack = dict(gamma=gamma, beta=beta, W=W, best_cs=best_cs,
                             dW_main=dW_main, gaps=gaps)
            best_main = best_cs
            # gate 3: main identity ln(g*xhat+beta)@dW == model gap
            xh = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
            recomp = np.sum((gamma * xh + beta) * dW_main, axis=1)
            idm = float(np.max(np.abs(recomp - gaps)))
        print(json.dumps(dict(ckpt=nm, gap=round(float(gaps.mean()), 4), argmax_bad=bad), ensure_ascii=False), flush=True)
    gap_full = np.array(gap_full)
    x_main = xs[0]

    A, B = counterfactuals(x_main, xs, gammas, betas, main_pack['dW_main'])
    rho_a = float(spearmanr(A, gap_full).statistic)
    rho_b = float(spearmanr(B, gap_full).statistic)

    frozen_idx = [ckpts.index(n_) for n_ in FROZEN6 if n_ in ckpts]
    rho_anchor = float(spearmanr(gap_full[frozen_idx],
                                 [acc1[n_] for n_ in FROZEN6 if n_ in ckpts]).statistic)
    gates_ok = (roundtrip_bad == 0 and total_bad == 0 and idm < GAP_TOL
                and rho_anchor <= -0.90)

    rates, spikes = gamma_spikes(gammas)
    valleys = [int(s[4:]) for s in steps if s[4:].isdigit()]
    rho_gnorm = float(spearmanr(gnorms, gap_full).statistic)
    rho_wnl = float(spearmanr(wnl_norms, gap_full).statistic)

    if not gates_ok:
        verdict = dict(verdict=f'TECH-FAIL（roundtrip={roundtrip_bad} argmax_bad={total_bad} '
                               f'main_identity={idm:.4f} anchor={rho_anchor:.4f}）',
                       next_step='禁解读；核查 hook/ln 语义/锚口径')
    else:
        v = verdict_from_rho(rho_a, rho_b)
        msg = {'PARAM-CARRIES': f'PARAM-CARRIES（E1：ρA={rho_a:.4f}≥0.70 且 ρB={rho_b:.4f}<0.50——参数演化直接承载振荡，激活演化非必需；与 P2k 互证）',
               'ACT-CARRIES': f'ACT-CARRIES（E1：ρB={rho_b:.4f}≥0.70 且 ρA={rho_a:.4f}<0.50——激活演化承载；与 P2k 冲突，触发排查）',
               'CO-DRIVEN': f'CO-DRIVEN（D16：ρA={rho_a:.4f} ρB={rho_b:.4f} 均≥0.50——乘积双侧共同驱动）',
               'MIXED': f'MIXED（D16：ρA={rho_a:.4f} ρB={rho_b:.4f}）'}[v]
        verdict = dict(verdict=msg, next_step='γ 相变剖面与 24 谷对齐写入 MEMO；反事实=冻结对照非因果干预')

    report = dict(kind='p2l-paramchan', phase=3831,
                  prereg='COLOUR_P2L_PYTHIA_PARAMCHAN_PREREG_v1.md',
                  verdict=verdict, n_ckpt=len(ckpts), n_case=32,
                  tech=dict(roundtrip_bad=roundtrip_bad, argmax_bad=total_bad,
                            main_identity=idm, gap_tol=GAP_TOL,
                            anchor_frozen6_rho=round(rho_anchor, 4), frozen6=FROZEN6),
                  results=dict(rhoA=round(rho_a, 4), rhoB=round(rho_b, 4),
                               gamma_spike_ckpt=[ckpts[i + 1] for i in spikes],
                               gamma_spike_rate_mult=5.0,
                               rho_gamma_norm=round(rho_gnorm, 4),
                               rho_Wnl_norm=round(rho_wnl, 4),
                               gapA_frozen6=[round(float(x), 4) for x in A[frozen_idx]],
                               gapB_frozen6=[round(float(x), 4) for x in B[frozen_idx]],
                               gap_full_frozen6=[round(float(x), 4) for x in gap_full[frozen_idx]]),
                  note='A=参数演化激活冻结；B=激活演化参数冻结；dW_main 逐案（main best_c）；'
                       '反事实=冻结对照剖面非因果干预；去重重启混淆并列禁单因')
    sfx = '_smoke' if smoke else ''
    (OUT / f'report{sfx}.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    rows = [dict(ckpt=ckpts[k], gap=round(float(gap_full[k]), 4),
                 gapA=round(float(A[k]), 4), gapB=round(float(B[k]), 4),
                 gamma_norm=round(gnorms[k], 4)) for k in range(len(ckpts))]
    (OUT / f'scan_results{sfx}.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    if not smoke:
        np.savez_compressed(OUT / 'series.npz',
                            gap_full=gap_full.astype(np.float32), gapA=A.astype(np.float32),
                            gapB=B.astype(np.float32), gamma_norm=np.array(gnorms, dtype=np.float32),
                            ckpts=np.array(ckpts))
    print('P2L-VERDICT:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('p2l done ->', OUT / f'report{sfx}.json', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        main(smoke=True)
    else:
        main()
