# -*- coding: utf-8 -*-
"""P2p pythia-410m natlang scale test (Phase 3835, CPU).

Question (domain-gen family 3/3): at 410m scale, does the NL task establish
(chain1 acc up: modulation base exists?) and does strong coupling
(|rho(gap,chain1 acc)|>=0.85) appear? Also: is AMPLIFY-DEAD (R=8 hurts) 160m-
specific? Materials and skeleton verbatim from P2n/P2o; checkpoint subset of
17 evenly spaced revisions (subset-aliasing noted in prereg; 160m matched-
subset baselines recomputed zero-forward from P2n/P2o archives).

Prereg: COLOUR_P2P_PYTHIA410M_NATLANG_PREREG_v1.
Usage: python unaided_colour_p2p_pythia410m_natlang.py [selftest|smoke]
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2p_pythia410m_natlang'
OUT.mkdir(parents=True, exist_ok=True)

import torch
from transformers import GPTNeoXForCausalLM, AutoTokenizer
torch.set_num_threads(4)

spec = importlib.util.spec_from_file_location(
    'p2n', REPO / 'tests/gpt5/unaided_colour_p2n_pythia_natlang.py')
P2N = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P2N)
spo = importlib.util.spec_from_file_location(
    'p2o', REPO / 'tests/gpt5/unaided_colour_p2o_pythia_natlang_amp.py')
P2O = importlib.util.module_from_spec(spo)
spo.loader.exec_module(P2O)

BASE = REPO / 'models/hf/pythia-410m'
TOK = AutoTokenizer.from_pretrained(str(BASE))
GAP_TOL = 0.05
CKPTS = ['main', 'step0'] + [f'step{i}' for i in range(9000, 126001, 9000)] + ['step143000']
assert len(CKPTS) == 17

enc = lambda txt: TOK(txt, add_special_tokens=False)['input_ids']


def mat_ids_410():
    out = []
    for m in P2N.MATERIALS:
        e = TOK.encode(' ' + m, add_special_tokens=False)
        assert len(e) == 1, (m, e)
        out.append(e[0])
    assert len(set(out)) == len(P2N.MATERIALS)
    return out


def verdict_from(rho, max_chain_frac):
    """Prereg tree, primary arm R=1@410m; lazy single-branch name."""
    if max_chain_frac < 4 / 16:
        return 'MATERIAL-DEAD'
    if abs(rho) >= 0.85 and max_chain_frac >= 6 / 16:
        return 'SCALE-COUPLING-STRONG'
    if max_chain_frac >= 10 / 16 and -0.60 < rho < 0.60:
        return 'SCALE-INVARIANT-WEAK'
    return 'MIXED'


def selftest():
    # 1) string-layer case builder equals P2n archive cases (R=1)
    c1 = P2O.build_cases_amp(1)
    ref = P2N.build_cases()
    assert len(c1) == len(ref) == 48
    for a, b in zip(c1, ref):
        assert a == b
    c8 = P2O.build_cases_amp(8)
    p8 = next(c for c in c8 if c['group'] == 'chain1' and c['pair'] == 0)
    body = [l for l in p8['prompt'].split('\n') if 'made of' in l and 'same material' not in l]
    assert len(body) == 8
    # 2) 410m tokenizer: materials single-token, ids equal 160m's (same vocab sanity)
    mids410 = mat_ids_410()
    TOK160 = P2N.TOK
    mids160 = [TOK160.encode(' ' + m, add_special_tokens=False).ids[0] for m in P2N.MATERIALS]
    assert mids410 == mids160, (mids410[:4], mids160[:4])
    # 3) roundtrip with 410m tokenizer
    for c in c1 + c8:
        assert TOK.decode(enc(c['prompt'])) == c['prompt']
    # 4) ckpt subset size
    assert len(CKPTS) == 17 and CKPTS[2] == 'step9000' and CKPTS[-1] == 'step143000'
    # 5) verdict tree (fractions!)
    assert verdict_from(-0.90, 8 / 16) == 'SCALE-COUPLING-STRONG'
    assert verdict_from(-0.10, 12 / 16) == 'SCALE-INVARIANT-WEAK'
    assert verdict_from(-0.90, 3 / 16) == 'MATERIAL-DEAD'
    assert verdict_from(-0.70, 8 / 16) == 'MIXED'
    print('P2P-SELFTEST-OK')


def run_ckpt(ckpt_dir, cases, mids, nl_id, arm):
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
    greedy_mat = P2N.greedy_mat
    rows = []
    bad_det = 0
    max_mis = 0.0
    for ci, case in enumerate(cases):
        if case['group'] == 'base':
            continue
        ids = enc(case['prompt'])
        with torch.no_grad():
            lg_a = model(torch.tensor([ids])).logits[0, -1].detach().numpy().astype(np.float64)
        x_prompt = box['x'].copy()  # snapshot BEFORE greedy forwards overwrite hook slot
        top1_a = int(np.argmax(lg_a))
        if ci % 16 == 0:
            with torch.no_grad():
                lg_b = model(torch.tensor([ids])).logits[0, -1].detach().numpy().astype(np.float64)
            if int(np.argmax(lg_b)) != top1_a:
                bad_det += 1
        emitted, _ = greedy_mat(model, list(ids), set(mids))
        best_m = max(mids, key=lambda t: lg_a[t])
        gap_full = float(lg_a[nl_id] - lg_a[best_m])
        dW = w_nl - W[best_m]
        x = x_prompt
        xhat = (x - x.mean()) / x.std()
        recomp = float(xhat @ dW) + float(((gamma - 1.0) * xhat) @ dW) + float(beta @ dW)
        max_mis = max(max_mis, abs(recomp - gap_full))
        rows.append(dict(ckpt=ckpt_dir.name, ci=ci, arm=arm, group=case['group'],
                         pair=case['pair'], taught=case['taught'],
                         emitted=TOK.decode([emitted]) if emitted else None,
                         ok=int(emitted == TOK.encode(' ' + case['taught'], add_special_tokens=False)[0]),
                         top1=top1_a, best_m=best_m, gap_full=round(gap_full, 4)))
    del model
    return rows, bad_det, max_mis


def main():
    from scipy.stats import spearmanr
    cases1 = P2O.build_cases_amp(1)
    cases8 = P2O.build_cases_amp(8)
    mids = mat_ids_410()
    nl_id = TOK.encode('\n', add_special_tokens=False)
    assert len(nl_id) == 1, nl_id
    nl_id = nl_id[0]

    is_smoke = False
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        is_smoke = True
        CK = {'main', 'step0', 'step99000', 'step143000'}
        global CKPTS
        CKPTS = [c for c in CKPTS if c in CK]
        assert len(CKPTS) == 4, CKPTS

    all_rows = []
    total_det, all_mis = 0, 0.0
    for nm in CKPTS:
        rows1, det1, mis1 = run_ckpt(BASE / nm, cases1, mids, nl_id, 'r1')
        rows8, det8, mis8 = run_ckpt(BASE / nm, cases8, mids, nl_id, 'r8')
        total_det += det1 + det8
        all_mis = max(all_mis, mis1, mis8)
        all_rows.extend(rows1)
        all_rows.extend(rows8)
        agg = {}
        for arm, rows in (('r1', rows1), ('r8', rows8)):
            agg[arm] = {g: sum(r['ok'] for r in rows if r['group'] == g)
                        for g in ('direct', 'chain1')}
        print(json.dumps(dict(ckpt=nm, det=det1 + det8, mis=round(max(mis1, mis8), 4),
                              r1_direct=agg['r1']['direct'], r1_chain1=agg['r1']['chain1'],
                              r8_direct=agg['r8']['direct'], r8_chain1=agg['r8']['chain1']),
                          ensure_ascii=False), flush=True)

    aggs = {}
    for nm in CKPTS:
        aggs[nm] = {}
        for arm in ('r1', 'r8'):
            rs = [r for r in all_rows if r['ckpt'] == nm and r['arm'] == arm]
            aggs[nm][arm] = dict(
                gap_mean=float(np.mean([r['gap_full'] for r in rs])),
                direct_acc=sum(r['ok'] for r in rs if r['group'] == 'direct') / 16.0,
                chain1_acc=sum(r['ok'] for r in rs if r['group'] == 'chain1') / 16.0)

    gaps1 = [aggs[nm]['r1']['gap_mean'] for nm in CKPTS]
    accs1 = [aggs[nm]['r1']['chain1_acc'] for nm in CKPTS]
    daccs1 = [aggs[nm]['r1']['direct_acc'] for nm in CKPTS]
    rho_r1 = float(spearmanr(gaps1, accs1).statistic)
    rho_r1_direct = float(spearmanr(gaps1, daccs1).statistic)
    max_c1_frac = max(accs1)
    max_c1 = max_c1_frac * 16
    max_d1 = max(daccs1) * 16
    gaps8 = [aggs[nm]['r8']['gap_mean'] for nm in CKPTS]
    accs8 = [aggs[nm]['r8']['chain1_acc'] for nm in CKPTS]
    rho_r8 = float(spearmanr(gaps8, accs8).statistic)
    max_c8 = max(accs8) * 16
    mean_c8 = float(np.mean(accs8)) * 16

    # 160m matched-subset baselines (zero forward, from archives)
    p2n_rep = json.loads((REPO / 'tests/gpt5/result/unaided_colour_p2n_pythia_natlang/report.json')
                         .read_text(encoding='utf-8'))
    p2o_rep = json.loads((REPO / 'tests/gpt5/result/unaided_colour_p2o_pythia_natlang_amp/report.json')
                         .read_text(encoding='utf-8'))
    common = [nm for nm in CKPTS if nm in p2n_rep['aggs']]
    b160_r1_acc = [p2n_rep['aggs'][nm]['chain1_acc'] for nm in common]
    b160_r1_gap = [p2n_rep['aggs'][nm]['gap_mean'] for nm in common]
    b160_rho_r1 = round(float(spearmanr(b160_r1_gap, b160_r1_acc).statistic), 4)
    b160_max_c1 = round(max(b160_r1_acc) * 16)
    b160_r8_acc = [p2o_rep['aggs'][nm]['r8']['chain1_acc'] for nm in common if nm in p2o_rep['aggs']]
    b160_max_c8 = round(max(b160_r8_acc) * 16)

    roundtrip_bad = sum(1 for c in cases1 + cases8
                        if TOK.decode(enc(c['prompt'])) != c['prompt'])

    if roundtrip_bad or total_det or all_mis >= GAP_TOL:
        vname = 'TECH-FAIL'
        msg = (f'TECH-FAIL（roundtrip={roundtrip_bad} det_bad={total_det} '
               f'max_mismatch={all_mis:.4f}）')
        nxt = '禁解读；核查 410m hook/ln 语义与材料 id'
    else:
        vname = verdict_from(rho_r1, max_c1_frac)
        if vname == 'SCALE-COUPLING-STRONG':
            msg = (f'SCALE-COUPLING-STRONG（E1：|ρ_R1(410m)|={abs(rho_r1):.4f}≥0.85 且 '
                   f'max chain1 acc={max_c1:.0f}/16≥6——强耦合随规模出现，160m 外推失败被规模限定）')
            nxt = '三层分解外推边界含规模维；MEMO'
        elif vname == 'SCALE-INVARIANT-WEAK':
            msg = (f'SCALE-INVARIANT-WEAK（E1：max chain1 acc={max_c1:.0f}/16≥10 而 '
                   f'|ρ_R1|={abs(rho_r1):.4f}<0.60——确立度抬升耦合仍弱，调制假说在规模维失败）')
            nxt = '强耦合标记颜色域（规模无关）；MEMO'
        elif vname == 'MATERIAL-DEAD':
            msg = (f'MATERIAL-DEAD（D16：max chain1 acc={max_c1:.0f}/16<4——410m 上材料仍不成立）')
            nxt = '换域或换模型族；MEMO'
        else:
            msg = (f'MIXED（D16：ρ_R1={rho_r1:.4f} max_c1={max_c1:.0f}/16 max_d1={max_d1:.0f}/16——'
                   f'确立度/耦合不同时达门）')
            nxt = '如实报告 MDE 敏感性（n=17）；MEMO'

    # gap amplitude comparison (descriptive)
    amp_160 = float(np.std([p2n_rep['aggs'][nm]['gap_mean'] for nm in common]))
    amp_410 = float(np.std(gaps1))

    verdict = dict(verdict=msg, next_step=nxt)
    report = dict(kind='p2p-410m-natlang', phase=3835,
                  prereg='COLOUR_P2P_PYTHIA410M_NATLANG_PREREG_v1.md',
                  verdict=verdict, n_ckpt=len(CKPTS), n_pair=16,
                  smoke=is_smoke,
                  tech=dict(roundtrip_bad=roundtrip_bad, det_bad=total_det,
                            max_mismatch=round(all_mis, 5), gap_tol=GAP_TOL,
                            max_r1_chain1=int(max_c1), max_r1_direct=int(max_d1),
                            max_r8_chain1=int(max_c8), mean_r8_chain1=round(mean_c8, 2)),
                  results=dict(rho_gap_acc_r1=round(rho_r1, 4),
                               rho_gap_direct_r1=round(rho_r1_direct, 4),
                               rho_gap_acc_r8=round(rho_r8, 4),
                               baseline160=dict(subset_rho_r1=b160_rho_r1,
                                                max_chain1_r1=b160_max_c1,
                                                max_chain1_r8=b160_max_c8,
                                                gap_amp_r1_160=round(amp_160, 4),
                                                gap_amp_r1_410=round(amp_410, 4)),
                               frozen4={nm: dict(r1_chain1=round(aggs[nm]['r1']['chain1_acc'] * 16),
                                                 r8_chain1=round(aggs[nm]['r8']['chain1_acc'] * 16),
                                                 r1_gap=round(aggs[nm]['r1']['gap_mean'], 3))
                                        for nm in ('main', 'step0', 'step99000', 'step143000')
                                        if nm in aggs}),
                  aggs={k: {a: {kk: round(vv, 4) for kk, vv in v.items()}
                            for a, v in v2.items()} for k, v2 in aggs.items()},
                  ckpts=CKPTS,
                  note='17 ckpt 子集（混叠声明见 prereg）；160m 基线=同子集归档重算；材料/口径逐字同 P2n/P2o')
    if not is_smoke:
        (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
        (OUT / 'scan_results.jsonl').write_text(
            '\n'.join(json.dumps(r, ensure_ascii=False) for r in all_rows) + '\n', encoding='utf-8')
    print('P2P-VERDICT:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('p2p done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    else:
        main()
