# -*- coding: utf-8 -*-
"""P2j pythia gamma dim-level carrier localization (Phase 3829, CPU).

Question (gap family 2/3, P2i MIXED follow-up): WHICH gamma dims carry the
'\n'-vs-colour gap oscillation? Is the dim-level structure stable across
training? Is "gamma weighting == the whole mechanism" (family-closure test)?

P2i established: gain_term drives (rho=0.7306), merged gamma*xhat carrier
0.8217, adjacent top-5 dim Jaccard 0.61. P2j decomposes gain_term to dim
resolution: c_d = (gamma_d*xhat_d + beta_d)*dW_d (identity: sum_d c_d ==
gap_full), ranks dims by |spearman(per-dim series, gap series)| across 155
ckpts, tests split-half stability + joint capture.

Design frozen in prereg COLOUR_P2J_PYTHIA_GAMDIM_PREREG_v1:
- gates (fail-fast): roundtrip 32/32; argmax anchor vs P2g 155x32;
  per-case dim-identity |sum(c)-gap_full|<0.05 ALL rows; shape anchor v1b
  (6 frozen ckpts, rho(gap, P2b chain1 acc) <= -0.90).
- verdicts: TECH-FAIL / DIM-STABLE (E1, family closes) / DIM-DRIFT (E1,
  family closes) / MIXED (D16).

Usage: python unaided_colour_p2j_pythia_gamdim.py [selftest]
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2j_pythia_gamdim'
OUT.mkdir(parents=True, exist_ok=True)

import torch
torch.set_num_threads(4)

sp_i = importlib.util.spec_from_file_location(
    'p2i', REPO / 'tests/gpt5/unaided_colour_p2i_pythia_lngap.py')
PI = importlib.util.module_from_spec(sp_i)
sp_i.loader.exec_module(PI)  # brings TOK, enc, colour_ids, p2g_argmax_map, P2E, P2B

TOK = PI.TOK
BASE = REPO / 'models/hf/pythia-160m'
GAP_TOL = 0.05
FROZEN6 = ['main', 'step96000', 'step101000', 'step103000', 'step104000', 'step106000']


def jaccard(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def dim_rank(C, gap):
    """Frozen ranking: guard std>0 & std>=median(std); rank by |spearman| desc.
    Returns (rho array, order array)."""
    from scipy.stats import spearmanr
    n, d = C.shape
    stds = C.std(axis=0)
    med = float(np.median(stds))
    guard = (stds > 0) & (stds >= med)
    rho = np.zeros(d)
    for j in range(d):
        if not guard[j]:
            rho[j] = 0.0
            continue
        r = spearmanr(C[:, j], gap).statistic
        rho[j] = 0.0 if np.isnan(r) else float(r)
    order = np.array([j for j in np.argsort(-np.abs(rho)) if guard[j]])
    return rho, order


def split_half(C, gap, n_ck, K=20):
    """top-K by half, disjoint 0:mid / mid+1:end (skip middle if odd)."""
    mid = n_ck // 2
    h1 = list(range(0, mid))
    h2 = list(range(mid + 1, n_ck)) if n_ck % 2 else list(range(mid, n_ck))
    _, o1 = dim_rank(C[h1], gap[h1])
    _, o2 = dim_rank(C[h2], gap[h2])
    return set(o1[:K].tolist()), set(o2[:K].tolist())


def adjacent_jac(rows_mag, K=20):
    """per-ckpt mean|c| top-K adjacent Jaccard (magnitude notion)."""
    jac, prev = [], None
    for m in rows_mag:
        top = set(np.argsort(-m)[:K].tolist())
        if prev is not None:
            jac.append(jaccard(top, prev))
        prev = top
    return jac


# ---------- selftest ----------

def selftest():
    rng = np.random.default_rng(29)
    n, d, K = 155, 64, 5
    # 1) synthetic carriers recovered exactly
    gap = np.sin(np.linspace(0, 9 * np.pi, n)) + rng.normal(0, .01, n)
    C = rng.normal(0, .3, (n, d))
    carriers = rng.choice(d, K, replace=False)
    for j in carriers:
        C[:, j] = gap * rng.normal(1, .02) + rng.normal(0, .01, n)  # near-perfect track
    C = C - C.mean(axis=0, keepdims=True)
    rho, order = dim_rank(C, gap)
    top = set(order[:K].tolist())
    assert top == set(carriers.tolist()), (top, carriers)
    # 2) joint capture ~1.0 for true carriers
    from scipy.stats import spearmanr
    j = spearmanr(C[:, carriers].sum(axis=1), gap).statistic
    assert j > 0.98, j
    # 3) split-half Jaccard = 1.0 on stable structure
    s1, s2 = split_half(C, gap, n, K)
    assert jaccard(s1, s2) == 1.0, (s1, s2)
    # 4) identity math: sum((gamma*xhat+beta)*dW) == (gamma*xhat+beta)@dW
    x = rng.normal(0, 3, d)
    gamma = rng.normal(1, .3, d)
    beta = rng.normal(0, .5, d)
    dW = rng.normal(0, 1, d)
    xhat = (x - x.mean()) / x.std()
    cv = (gamma * xhat + beta) * dW
    assert abs(cv.sum() - (gamma * xhat + beta) @ dW) < 1e-9
    # 5) degenerate constant dim excluded by guard (no NaN crash)
    C2 = C.copy()
    C2[:, 0] = 1.0
    rho2, order2 = dim_rank(C2, gap)
    assert 0 not in order2[:K] and not np.isnan(rho2).any()
    # 6) adjacent magnitude Jaccard: constant rows -> 1.0
    rows = [np.abs(np.arange(d, dtype=float) + i * 0.0) for i in range(10)]
    assert all(v == 1.0 for v in adjacent_jac(rows, 5))
    # 7) drifting structure -> low adjacent Jaccard
    rows_d = [np.eye(d)[i % d] for i in range(10)]
    assert max(adjacent_jac(rows_d, 1)) == 0.0
    print('P2J-SELFTEST-OK')


# ---------- main ----------

def run_ckpt(ckpt_dir, cases, nl_id, cids, anchor_rows, CIDs):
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
    w_nl = W[nl_id]
    n_case = len(cases)
    Ck = np.zeros((n_case, gamma.shape[0]))
    gaps = np.zeros(n_case)
    bad, mism = 0, 0.0
    mag_rows = np.zeros(gamma.shape[0])
    for ci, case in enumerate(cases):
        ids = PI.enc(case['prompt']).ids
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
        xhat = (x - x.mean()) / x.std()
        cv = (gamma * xhat + beta) * dW
        mism = max(mism, abs(float(cv.sum()) - gap_full))
        Ck[ci] = cv
        mag_rows += np.abs(cv) / n_case
        gaps[ci] = gap_full
        del box['x']
    del model
    return Ck.mean(axis=0), float(gaps.mean()), mag_rows, bad, mism


def annotate(order, dims_info, K=10):
    """main-ckpt identity annotation for top-K dims (profile, no gate)."""
    gamma_m, W_U, nl_id, cids = dims_info
    out = []
    nl_rank = None
    col_rank = {}
    for j in order[:K]:
        col_w = np.abs(W_U[:, j])
        rank = np.argsort(-col_w)
        r_nl = int(np.where(rank == nl_id)[0][0])
        nl_rank = r_nl if nl_rank is None else min(nl_rank, r_nl)
        for t in cids:
            r_c = int(np.where(rank == t)[0][0])
            col_rank[TOK.decode([t])] = min(col_rank.get(TOK.decode([t]), 10 ** 9), r_c)
        top_tok = [(TOK.decode([int(t)]), round(float(W_U[int(t), j]), 4))
                   for t in rank[:3]]
        out.append(dict(dim=int(j), gamma_main=round(float(gamma_m[j]), 4),
                        nl_rank=r_nl, top3_tokens=top_tok))
    return out, nl_rank, col_rank


def main(smoke=False):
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
        assert len(ckpts) == 6, ckpts

    n_ck = len(ckpts)
    d_model = 768
    C = np.zeros((n_ck, d_model), dtype=np.float64)
    gamma_mat = np.zeros((n_ck, d_model), dtype=np.float32)
    mag_mat = np.zeros((n_ck, d_model), dtype=np.float32)
    gap_series = np.zeros(n_ck)
    rows = []
    total_bad, all_mism = 0, 0.0
    for i, nm in enumerate(ckpts):
        Ck, gk, mk, bad, mism = run_ckpt(BASE / nm, cases, nl_id, cids, anchor, cids)
        C[i] = Ck
        gamma_mat[i] = 0.0  # filled below only if needed; keep C as archive
        mag_mat[i] = mk.astype(np.float32)
        gap_series[i] = gk
        total_bad += bad
        all_mism = max(all_mism, mism)
        rows.append(dict(ckpt=nm, gap_mean=round(gk, 4), argmax_bad=bad,
                         id_mismatch=round(mism, 6)))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    # main ckpt params for annotation
    from transformers import GPTNeoXForCausalLM
    m0 = GPTNeoXForCausalLM.from_pretrained(str(BASE / 'main'), torch_dtype=torch.float32).eval()
    gamma_m = m0.gpt_neox.final_layer_norm.weight.detach().numpy().astype(np.float64)
    W_U = m0.embed_out.weight.detach().numpy().astype(np.float64) \
        if hasattr(m0, 'embed_out') else m0.lm_head.weight.detach().numpy().astype(np.float64)
    del m0

    # gates
    from scipy.stats import spearmanr
    frozen_idx = [ckpts.index(n) for n in FROZEN6]
    rho_anchor = float(spearmanr(gap_series[frozen_idx],
                                 [acc1[n] for n in FROZEN6]).statistic)
    gates_ok = (roundtrip_bad == 0 and total_bad == 0 and all_mism < GAP_TOL
                and rho_anchor <= -0.90)

    rho, order = dim_rank(C, gap_series)
    tops = {K: set(order[:K].tolist()) for K in (5, 20, 50)}
    joint = {K: float(spearmanr(C[:, sorted(tops[K])].sum(axis=1), gap_series).statistic)
             for K in (5, 20, 50)}
    s1, s2 = split_half(C, gap_series, n_ck, 20)
    jac_sh = jaccard(s1, s2)
    jac_adj = adjacent_jac(list(mag_mat), 20)
    ann, nl_rank, col_rank = annotate(order, (gamma_m, W_U, nl_id, cids), 10)

    # P2i top5 frequency set cross-check (main ckpt)
    p2i_rows = [json.loads(s) for s in
                (REPO / 'tests/gpt5/result/unaided_colour_p2i_pythia_lngap/scan_results.jsonl')
                .read_text(encoding='utf-8').splitlines()]
    from collections import Counter
    cnt = Counter(tuple(r['top5_dims']) for r in p2i_rows if r['ckpt'] == 'main')
    p2i_set = {d for d, _ in cnt.most_common(5)}
    cross = dict(p2i_main_top5=sorted(p2i_set),
                 overlap_with_p2j_top20=sorted(p2i_set & tops[20]),
                 jaccard=round(jaccard(p2i_set, tops[20]), 4))

    if not gates_ok:
        verdict = dict(verdict=f'TECH-FAIL（roundtrip={roundtrip_bad} argmax_bad={total_bad} '
                               f'max_mismatch={all_mism} anchor={rho_anchor:.4f}）',
                       next_step='禁解读；核查 hook/材料/锚口径')
    elif jac_sh >= 0.60 and joint[20] >= 0.90:
        verdict = dict(verdict=f'DIM-STABLE（E1：split-half Jaccard={jac_sh:.2f}≥0.60 且 '
                               f'top20 联合捕获 ρ={joint[20]:.4f}≥0.90——γ 维级结构训练恒定承载振荡，'
                               f'γ 加权=机制载体成立）',
                       next_step='家族收束：第 3 轮不开；身份注释写入 MEMO')
    elif jac_sh < 0.40 and joint[20] < 0.70:
        verdict = dict(verdict=f'DIM-DRIFT（E1：split-half Jaccard={jac_sh:.2f}<0.40 且 '
                               f'联合捕获 ρ={joint[20]:.4f}<0.70——无稳定小维集，γ 加权分布式/时变）',
                       next_step='家族收束：维身份追踪性价比已尽')
    else:
        verdict = dict(verdict=f'MIXED（D16：split-half Jaccard={jac_sh:.2f} joint20={joint[20]:.4f} '
                               f'joint5={joint[5]:.4f} joint50={joint[50]:.4f}）',
                       next_step='仅在明确单向缺口时考虑第 3 轮')

    report = dict(kind='p2j-gamdim', phase=3829,
                  prereg='COLOUR_P2J_PYTHIA_GAMDIM_PREREG_v1.md',
                  verdict=verdict, n_ckpt=len(ckpts), n_case=32,
                  tech=dict(roundtrip_bad=roundtrip_bad, argmax_bad=total_bad,
                            max_id_mismatch=all_mism, gap_tol=GAP_TOL,
                            anchor_frozen6_rho=round(rho_anchor, 4),
                            frozen6=FROZEN6),
                  results=dict(split_half_jaccard=round(jac_sh, 4),
                               set1=sorted(s1), set2=sorted(s2),
                               joint_capture={str(k): round(v, 4) for k, v in joint.items()},
                               adjacent_jaccard_mean=round(float(np.mean(jac_adj)), 4),
                               adjacent_jaccard_min=round(float(np.min(jac_adj)), 4),
                               top20=sorted(tops[20]),
                               top20_rho={str(d): round(float(rho[d]), 4) for d in sorted(tops[20])},
                               annotation=ann, nl_rank_main_min=nl_rank,
                               colour_rank_main={k: v for k, v in sorted(col_rank.items(), key=lambda x: x[1])},
                               p2i_cross=cross),
                  note='c_d=(γ_d·x̂_d+β_d)·ΔW_d；排序=|spearman(逐维序列,gap)|+退化护栏；'
                       'split-half=前77 vs 后77（跳过中间）；相邻 Jaccard=逐 ckpt mean|c| top20；'
                       '语料去重重启混淆并列；Spearman 极端组放大并列')
    sfx = '_smoke' if smoke else ''
    (OUT / f'report{sfx}.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT / f'scan_results{sfx}.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    if not smoke:
        np.savez_compressed(OUT / 'dimseries.npz',
                            C=C.astype(np.float32), gap_series=gap_series.astype(np.float32),
                            mag_mat=mag_mat, ckpts=np.array(ckpts))
    print('P2J-VERDICT:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('p2j done ->', OUT / f'report{sfx}.json', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        main(smoke=True)
    else:
        main()
