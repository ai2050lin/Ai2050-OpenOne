# -*- coding: utf-8 -*-
"""P2i pythia nl-gap upstream: LayerNorm decomposition (Phase 3828, CPU).

Question (P2 synthesis open item #1): the '\n'-vs-colour emission logit gap
oscillates across training (rho=-0.986 with chain acc; P2e). Geometry is flat
(P2h), so the mechanism lives at/after the final LayerNorm. Decompose the gap
into raw-direction (x), normalization (mu/sigma), and per-dim gain (gamma)
terms across all 155 ckpts.

Verified premise (this round, main ckpt): GPTNeoX hidden_states[-1] is the
POST-final-ln state (hs[-1]@W_U == model logits, diff 6e-4); the pre-ln final
residual is NOT cached -- captured via forward hook on gpt_neox.layers[-1].
(deepseek-line C9 lesson reproduced cross-model.)

Design frozen in prereg COLOUR_P2I_PYTHIA_LNGAP_PREREG_v1:
- per-case: gap_full = lg_nl - max_c lg_colour; dW = W_U[nl] - W_U[best_c];
  gap_nogain = xhat@dW; gap_raw = x@dW; gain = gap_full - gap_nogain.
- gates (fail-fast): roundtrip 32/32; per-case argmax identity vs P2g
  cases.jsonl for ALL 155x32 rows; |recomputed gap_full - model gap| < 0.05;
  shape anchor corr(mean gap_full, P2b direct acc) <= -0.90.
- verdicts: TECH-FAIL / LN-IRRELEVANT (E1) / NORM-DOMINATED (E1) /
  GAIN-DOMINATED (E1) / MIXED (D16).

Usage: python unaided_colour_p2i_pythia_lngap.py [selftest]
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2i_pythia_lngap'
OUT.mkdir(parents=True, exist_ok=True)

import torch
from transformers import GPTNeoXForCausalLM
torch.set_num_threads(4)

spec = importlib.util.spec_from_file_location(
    'p2e', REPO / 'tests/gpt5/unaided_colour_p2e_pythia_newline.py')
P2E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P2E)

sp2 = importlib.util.spec_from_file_location(
    'p2b', REPO / 'tests/gpt5/unaided_colour_p2b_pythia_crystal.py')
P2B = importlib.util.module_from_spec(sp2)
sp2.loader.exec_module(P2B)

TOK = P2E.TOK
BASE = REPO / 'models/hf/pythia-160m'
DEVICE = 'cpu'
NL_IDS = P2E.NL_IDS          # '\n' variants (prereg uses primary '\n' id set)
GAP_TOL = 0.05


def enc(txt):
    return P2E.enc(txt)


def colour_ids():
    """' '+colour single-token ids (11), sorted for determinism."""
    out = []
    for c in P2B.COLORS:
        e = TOK.encode(' ' + c, add_special_tokens=False).ids
        assert len(e) == 1, (c, e)
        out.append(e[0])
    assert len(set(out)) == 11
    return out


def p2g_argmax_map():
    """(ckpt, ci) -> top1 id from P2g per-case archive (anchor)."""
    m = {}
    for s in (REPO / 'tests/gpt5/result/unaided_colour_p2g_pythia_surface/cases.jsonl') \
            .read_text(encoding='utf-8').splitlines():
        r = json.loads(s)
        m[(r['ckpt'], r['ci'])] = r['top1']
    return m


# ---------- decomposition math ----------

def decompose(x, gamma, beta, dW, mu=None, sigma=None):
    """x (d,), gamma (d,), beta (d,), dW (d,). GPTNeoX ln_out = gamma*xhat + beta.
    Identity: gap_full == gap_std + gain_term + beta_term (+float noise)."""
    mu = float(x.mean()) if mu is None else mu
    sigma = float(x.std()) if sigma is None else sigma
    xhat = (x - mu) / sigma
    gap_std = float(xhat @ dW)
    gain_term = float(((gamma - 1.0) * xhat) @ dW)
    beta_term = float(beta @ dW)
    return dict(gap_std=gap_std,
                gain_term=gain_term,
                beta_term=beta_term,
                gap_raw=float(x @ dW),
                gap_full=float((gamma * xhat + beta) @ dW),
                gap_nogain=gap_std)  # legacy key


def top5_dim_share(x, gamma, beta, dW, mu=None, sigma=None, k=5):
    mu = float(x.mean()) if mu is None else mu
    sigma = float(x.std()) if sigma is None else sigma
    c = np.abs((gamma * (x - mu) / sigma + beta) * dW)
    s = c.sum()
    idx = np.argsort(-c)[:k]
    return float(c[idx].sum() / s), idx.tolist()


# ---------- selftest ----------

def selftest():
    rng = np.random.default_rng(11)
    d = 256
    # 1) exact identity: gap_full == gap_nogain + gain_term
    x = rng.normal(0, 3, d)
    gamma = rng.normal(1, .3, d).clip(.1)
    dW = rng.normal(0, 1, d)
    beta = rng.normal(0, .5, d)
    r = decompose(x, gamma, beta, dW)
    assert abs(r['gap_full'] - (r['gap_std'] + r['gain_term'] + r['beta_term'])) < 1e-8, r
    # 2) gamma==1,beta==0 -> gap_full == gap_std, gain and beta terms zero
    r2 = decompose(x, np.ones(d), np.zeros(d), dW)
    assert abs(r2['gain_term']) < 1e-10 and abs(r2['gap_full'] - r2['gap_std']) < 1e-10
    # 3) scale invariance of gap_std: x scaled by k>0 -> gap_std unchanged
    r3 = decompose(x * 7.5, gamma, beta, dW)
    assert abs(r3['gap_std'] - r['gap_std']) < 1e-8, (r3, r)
    # 4) top5 share in [0,1]; sorted |contribution| sanity with structured input
    sh, idx = top5_dim_share(x, gamma, beta, dW)
    assert 0 < sh <= 1.0 and len(idx) == 5, (sh, idx)
    xs = np.arange(d, dtype=float)
    sh2, _ = top5_dim_share(xs, np.ones(d), np.zeros(d), np.ones(d))
    assert sh2 > 5 / d, sh2  # arange top-5 strictly above uniform share
    # 5) raw gap scales with x, full gap invariant under x scaling (sigma absorbs)
    r4 = decompose(x * 7.5, gamma, beta, dW)
    assert abs(r4['gap_full'] - r['gap_full']) < 1e-6, (r4, r)
    print('P2I-SELFTEST-OK')


# ---------- main ----------

def run_ckpt(ckpt_dir, cases, CIDS, nl_id, cids, anchor_rows, ci_offset=0):
    model = GPTNeoXForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.float32).to(DEVICE).eval()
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
    w_nl = W[nl_id]
    rows, bad = [], 0
    for ci, case in enumerate(cases):
        ids = enc(case['prompt']).ids
        with torch.no_grad():
            outp = model(torch.tensor([ids]))
        lg = outp.logits[0, -1].detach().numpy().astype(np.float64)
        top1 = int(np.argmax(lg))
        if top1 != anchor_rows[(ckpt_dir.name, ci)]:
            bad += 1
        lg_nl = float(lg[nl_id])
        best_c = max(cids, key=lambda t: lg[t])
        gap_full = lg_nl - float(lg[best_c])
        dW = w_nl - W[best_c]
        x = box['x']
        dec = decompose(x, gamma, beta, dW)
        # identity gate: model gap == std + gain + beta (+float noise)
        recomp_full = dec['gap_std'] + dec['gain_term'] + dec['beta_term']
        mismatch = abs(recomp_full - gap_full)
        share, dims = top5_dim_share(x, gamma, beta, dW)
        rows.append(dict(ckpt=ckpt_dir.name, ci=ci, gap_full=round(gap_full, 4),
                         gap_std=round(dec['gap_std'], 4),
                         gain_term=round(dec['gain_term'], 4),
                         beta_term=round(dec['beta_term'], 4),
                         gap_raw=round(dec['gap_raw'], 4),
                         sigma=round(float(x.std()), 4),
                         recomp_mismatch=round(mismatch, 5),
                         top5_share=round(share, 4), top5_dims=dims,
                         top1=top1, best_c=best_c))
    del model
    return rows, bad


def main():
    cases = [c for c in P2B.build_cases() if c['group'] == 'chain1']
    rts = [TOK.decode(enc(c['prompt']).ids) == c['prompt'] for c in cases]
    roundtrip_bad = sum(1 for r in rts if not r)
    cids = colour_ids()
    nl_id = TOK.encode('\n', add_special_tokens=False).ids
    assert len(nl_id) == 1, nl_id
    nl_id = nl_id[0]
    anchor = p2g_argmax_map()
    assert len(anchor) == 155 * 32, len(anchor)

    # P2b direct acc series (shape anchor)
    p2b = [json.loads(s) for s in
           (REPO / 'tests/gpt5/result/unaided_colour_p2b_pythia_crystal/scan_results.jsonl')
           .read_text(encoding='utf-8').splitlines()]
    acc = {r['ckpt']: r['arms']['direct']['acc'] for r in p2b}
    steps = sorted([k for k in acc if k.startswith('step')], key=lambda s: int(s[4:]))
    ckpts = ['main'] + steps

    all_rows, total_bad, all_mismatch = [], 0, 0.0
    from scipy.stats import spearmanr
    for nm in ckpts:
        rows, bad = run_ckpt(BASE / nm, cases, None, nl_id, cids, anchor)
        total_bad += bad
        all_mismatch = max(all_mismatch, max(r['recomp_mismatch'] for r in rows))
        all_rows.extend(rows)
        print(json.dumps(dict(ckpt=nm, argmax_bad=bad, max_mismatch=all_mismatch), ensure_ascii=False), flush=True)

    # per-ckpt aggregates
    agg = {}
    for nm in ckpts:
        rs = [r for r in all_rows if r['ckpt'] == nm]
        agg[nm] = dict(gap_full=float(np.mean([r['gap_full'] for r in rs])),
                       gap_std=float(np.mean([r['gap_std'] for r in rs])),
                       gain_term=float(np.mean([r['gain_term'] for r in rs])),
                       beta_term=float(np.mean([r['beta_term'] for r in rs])),
                       gap_raw=float(np.mean([r['gap_raw'] for r in rs])),
                       sigma=float(np.mean([r['sigma'] for r in rs])),
                       top5_share=float(np.mean([r['top5_share'] for r in rs])))

    gf = [agg[nm]['gap_full'] for nm in ckpts]
    gs = [agg[nm]['gap_std'] for nm in ckpts]
    gt = [agg[nm]['gain_term'] for nm in ckpts]
    gb = [agg[nm]['beta_term'] for nm in ckpts]
    gr = [agg[nm]['gap_raw'] for nm in ckpts]
    accs = [acc[nm] for nm in ckpts]

    rho_anchor = round(float(spearmanr(gf, accs).statistic), 4)
    rho_std = round(float(spearmanr(gs, gf).statistic), 4)
    rho_gain = round(float(spearmanr(gt, gf).statistic), 4)
    rho_beta = round(float(spearmanr(gb, gf).statistic), 4)
    rho_raw = round(float(spearmanr(gr, gf).statistic), 4)
    rho_sigma = round(float(spearmanr([agg[nm]['sigma'] for nm in ckpts], gf).statistic), 4)
    rho_share = round(float(spearmanr([agg[nm]['top5_share'] for nm in ckpts], gf).statistic), 4)

    # verdicts (prereg order, v1a with beta)
    if roundtrip_bad or total_bad or all_mismatch >= GAP_TOL:
        verdict = dict(verdict=f'TECH-FAIL（roundtrip={roundtrip_bad} argmax_bad={total_bad} max_mismatch={all_mismatch}）',
                       next_step='禁解读；核查 hook/ln 语义/材料')
    elif rho_anchor > -0.90:
        verdict = dict(verdict=f'TECH-FAIL（形状锚不达：rho(gap,direct acc)={rho_anchor}>−0.90）',
                       next_step='禁解读；gap 定义与 P2e 口径核对')
    elif rho_raw >= 0.90:
        verdict = dict(verdict=f'LN-IRRELEVANT（E1：corr(gap_raw,gap_full)={rho_raw}≥0.90——raw 残差方向直接驱动 gap，ln 变换不参与振荡）',
                       next_step='振荡上游定位到 block 输出方向；写入 MEMO')
    elif rho_std >= 0.85 and rho_gain < 0.50 and rho_beta < 0.50:
        verdict = dict(verdict=f'NORM-DOMINATED（E1：corr(gap_std,gap_full)={rho_std}≥0.85，gain={rho_gain} β={rho_beta} 均<0.50——标准化 μ/σ 驱动）',
                       next_step='σ/μ 振荡源定位（哪个 block 写入大范数分量）')
    elif rho_gain >= 0.85 and rho_std < 0.50 and rho_beta < 0.50:
        verdict = dict(verdict=f'GAIN-DOMINATED（E1：corr(gain,gap_full)={rho_gain}≥0.85，std={rho_std} β={rho_beta} 均<0.50——逐维 gain γ⊙ 驱动）',
                       next_step='γ 维度身份与时序稳定性分析')
    elif rho_beta >= 0.85 and rho_std < 0.50 and rho_gain < 0.50:
        verdict = dict(verdict=f'BETA-DOMINATED（E1：corr(beta,gap_full)={rho_beta}≥0.85，std={rho_std} gain={rho_gain} 均<0.50——ln bias 项驱动）',
                       next_step='β 时序变化与 W_U 交互分析')
    else:
        verdict = dict(verdict=f'MIXED（D16：rho_raw={rho_raw} rho_std={rho_std} rho_gain={rho_gain} rho_beta={rho_beta}）',
                       next_step='多成分交织；按 rho 排序如实报告主次')

    # top-5 dim stability profile (adjacent Jaccard over steps)
    jac = []
    prev = None
    for nm in ckpts:
        rs = [r for r in all_rows if r['ckpt'] == nm]
        # dims of mean |contribution|: use per-case mean of top5 dims union weighted —
        # simpler: aggregate per-ckpt top dims by frequency
        from collections import Counter
        cnt = Counter(d for r in rs for d in r['top5_dims'])
        top = {d for d, _ in cnt.most_common(5)}
        if prev is not None:
            jac.append(len(top & prev) / max(1, len(top | prev)))
        prev = top
    report = dict(kind='p2i-lngap', phase=3828, prereg='COLOUR_P2I_PYTHIA_LNGAP_PREREG_v1.md',
        verdict=verdict, n_ckpt=len(ckpts), n_case=32,
        tech=dict(roundtrip_bad=roundtrip_bad, argmax_bad=total_bad, max_mismatch=all_mismatch, gap_tol=GAP_TOL),
        rho=dict(anchor_gap_acc=rho_anchor, std=rho_std, gain=rho_gain, beta=rho_beta,
                 raw=rho_raw, sigma=rho_sigma, top5_share=rho_share,
                 adjacent_dim_jaccard_mean=round(float(np.mean(jac)), 4) if jac else None),
        agg=agg,
        note='gap=ln_logit(\'\\n\')−max_c ln_logit(\' c\')；x=hook 抓最后一层 block 输出（pre-ln）；hs[-1] 为 post-ln（C9 教训跨模型复现）；语料去重重启混淆并列')
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT / 'scan_results.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in all_rows) + '\n', encoding='utf-8')
    print('P2I-VERDICT:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('p2i done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    else:
        main()
