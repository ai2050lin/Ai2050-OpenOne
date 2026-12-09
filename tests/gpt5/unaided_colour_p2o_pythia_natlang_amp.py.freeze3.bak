# -*- coding: utf-8 -*-
"""P2o pythia natlang amplified-teaching coupling recovery (Phase 3834, CPU).

Question (P2n open item): DOMAIN-DECORRELATED at R=1 (rho(gap,chain1 acc)=-0.59,
0.01 short of the -0.60 partial gate). Test the "prior strength modulates
coupling" hypothesis: does amplifying teaching (teach sentence x8) raise
chain-task establishment and restore strong coupling (|rho|>=0.85)?

Prereg: COLOUR_P2O_PYTHIA_NATLANG_AMP_PREREG_v1. Two arms R in {1,8}; R=1 must
reproduce P2n archived per-ckpt accs bit-exactly (external anchor, CPU
determinism). Judgment tree frozen in prereg.

Usage: python unaided_colour_p2o_pythia_natlang_amp.py [selftest|smoke]
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2o_pythia_natlang_amp'
OUT.mkdir(parents=True, exist_ok=True)

import torch
from transformers import GPTNeoXForCausalLM
torch.set_num_threads(4)

spec = importlib.util.spec_from_file_location(
    'p2n', REPO / 'tests/gpt5/unaided_colour_p2n_pythia_natlang.py')
P2N = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P2N)

TOK = P2N.TOK
BASE = P2N.BASE
GAP_TOL = 0.05
N_AMP = 8
P2N_REPORT = REPO / 'tests/gpt5/result/unaided_colour_p2n_pythia_natlang/report.json'

enc = P2N.enc


def build_cases_amp(r_amp):
    """P2n skeleton with teach repeated r_amp times; R=1 must equal p2n.build_cases()."""
    rng = np.random.default_rng(P2N.SEED)
    objs = list(P2N.OBJECTS)
    assert len(objs) == 2 * P2N.N_PAIRS
    pairs = [(objs[2 * i], objs[2 * i + 1]) for i in range(P2N.N_PAIRS)]
    taught = [P2N.MATERIALS[int(rng.integers(0, len(P2N.MATERIALS)))] for _ in pairs]
    cases = []
    for g in ('base', 'direct', 'chain1'):
        for pi, (A, B) in enumerate(pairs):
            mat = taught[pi]
            s_teach = f'The {A} is made of {mat}.'
            s_rel = f'The {B} is made of the same material as the {A}.'
            s_dir = f'The {B} is made of {mat}.'
            s_fill = P2N.P2B.FILL[pi % 2]
            if g == 'base':
                sents = []
            elif g == 'direct':
                sents = [s_teach] * r_amp + [s_fill, s_dir]
            else:
                sents = [s_teach] * r_amp + [s_fill, s_rel]
            prompt = (''.join(s + '\n' for s in sents)
                      + f'{P2N.ASK_PRE} {B}? Answer:')
            cases.append(dict(group=g, pair=pi, taught=mat, asked=B, prompt=prompt))
    return cases


def verdict_from(rho_r8, max_r8):
    """Lazy single-branch name (P2k lesson)."""
    if max_r8 < 6 / 16:
        return 'AMPLIFY-DEAD'
    if rho_r8 <= -0.85 and max_r8 >= 6 / 16:
        return 'MODULATION-CONFIRMED'
    if max_r8 >= 10 / 16 and -0.60 < rho_r8 < 0.60:
        return 'MODULATION-ABSENT'
    return 'MIXED'


def selftest():
    c1 = build_cases_amp(1)
    c8 = build_cases_amp(8)
    assert len(c1) == len(c8) == 3 * P2N.N_PAIRS
    # R=1 anchor: bit-equal to P2n archived cases
    ref = P2N.build_cases()
    for a, b in zip(c1, ref):
        assert a == b, (a, b)
    # R=8: teach repeated 8x, rest identical
    p8 = next(c for c in c8 if c['group'] == 'chain1' and c['pair'] == 0)
    body = p8['prompt'].split('\n')
    teach_lines = [l for l in body if l.startswith('The') and 'made of' in l and 'same material' not in l]
    assert len(teach_lines) == 8, len(teach_lines)
    assert p8['prompt'].endswith('? Answer:')
    # roundtrip both arms
    for c in c8:
        assert TOK.decode(enc(c['prompt']).ids) == c['prompt']
    # verdict tree
    assert verdict_from(-0.90, 8 / 16) == 'MODULATION-CONFIRMED'
    assert verdict_from(-0.10, 12 / 16) == 'MODULATION-ABSENT'
    assert verdict_from(-0.10, 4 / 16) == 'AMPLIFY-DEAD'
    assert verdict_from(-0.70, 10 / 16) == 'MIXED'
    mids = P2N.mat_ids()
    assert len(mids) == 12
    print('P2O-SELFTEST-OK')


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
        ids = enc(case['prompt']).ids
        with torch.no_grad():
            lg_a = model(torch.tensor([ids])).logits[0, -1].detach().numpy().astype(np.float64)
        x_prompt = box['x'].copy()  # snapshot BEFORE greedy forwards overwrite hook slot
        top1_a = int(np.argmax(lg_a))
        if ci % 16 == 0:  # one determinism check per arm per ckpt (first non-base case)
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
        rows.append(dict(ckpt=ckpt_dir.name, ci=ci, arm=arm, group=case['group'], pair=case['pair'],
                         taught=case['taught'],
                         emitted=TOK.decode([emitted]) if emitted else None,
                         ok=int(emitted == TOK.encode(' ' + case['taught'], add_special_tokens=False).ids[0]),
                         top1=top1_a, best_m=best_m, gap_full=round(gap_full, 4)))
    del model
    return rows, bad_det, max_mis


def main():
    from scipy.stats import spearmanr
    cases1 = build_cases_amp(1)
    cases8 = build_cases_amp(8)
    mids = P2N.mat_ids()
    nl_id = TOK.encode('\n', add_special_tokens=False).ids
    assert len(nl_id) == 1, nl_id
    nl_id = nl_id[0]

    p2b = [json.loads(s) for s in
           (REPO / 'tests/gpt5/result/unaided_colour_p2b_pythia_crystal/scan_results.jsonl')
           .read_text(encoding='utf-8').splitlines()]
    steps = sorted([r['ckpt'] for r in p2b if r['ckpt'].startswith('step')],
                   key=lambda s: int(s[4:]))
    ckpts = ['main'] + steps
    assert len(ckpts) == 155

    is_smoke = False
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        is_smoke = True
        keep = {'main', 'step0', 'step2000', 'step96000', 'step101000', 'step103000',
                'step104000', 'step106000'}
        ckpts = [c for c in ckpts if c in keep]
        assert len(ckpts) == 8, ckpts

    # P2n archived aggregates (R=1 anchor target)
    p2n_rep = json.loads(P2N_REPORT.read_text(encoding='utf-8'))

    all_rows = []
    total_det, all_mis = 0, 0.0
    for nm in ckpts:
        rows1, det1, mis1 = run_ckpt(BASE / nm, cases1, mids, nl_id, 'r1')
        rows8, det8, mis8 = run_ckpt(BASE / nm, cases8, mids, nl_id, 'r8')
        total_det += det1 + det8
        all_mis = max(all_mis, mis1, mis8)
        all_rows.extend(rows1)
        all_rows.extend(rows8)
        agg = {}
        for r_amp, rows in (('r1', rows1), ('r8', rows8)):
            agg[r_amp] = {g: sum(r['ok'] for r in rows if r['group'] == g)
                          for g in ('direct', 'chain1')}
        print(json.dumps(dict(ckpt=nm, det=det1 + det8, mis=round(max(mis1, mis8), 4),
                              r1_direct=agg['r1']['direct'], r1_chain1=agg['r1']['chain1'],
                              r8_direct=agg['r8']['direct'], r8_chain1=agg['r8']['chain1']),
                          ensure_ascii=False), flush=True)

    # aggregates per ckpt per arm
    aggs = {}
    for nm in ckpts:
        aggs[nm] = {}
        for r_amp in ('r1', 'r8'):
            rs = [r for r in all_rows if r['ckpt'] == nm and r['arm'] == r_amp]
            aggs[nm][r_amp] = dict(
                gap_mean=float(np.mean([r['gap_full'] for r in rs])),
                direct_acc=sum(r['ok'] for r in rs if r['group'] == 'direct') / 16.0,
                chain1_acc=sum(r['ok'] for r in rs if r['group'] == 'chain1') / 16.0)

    # R=1 anchor: bit-exact vs P2n archived aggs
    anchor_bad = 0
    for nm in ckpts:
        ref = p2n_rep['aggs'][nm]
        if (aggs[nm]['r1']['direct_acc'] != ref['direct_acc']
                or aggs[nm]['r1']['chain1_acc'] != ref['chain1_acc']):
            anchor_bad += 1

    gaps8 = [aggs[nm]['r8']['gap_mean'] for nm in ckpts]
    accs8 = [aggs[nm]['r8']['chain1_acc'] for nm in ckpts]
    daccs8 = [aggs[nm]['r8']['direct_acc'] for nm in ckpts]
    accs1 = [aggs[nm]['r1']['chain1_acc'] for nm in ckpts]
    rho_r8 = float(spearmanr(gaps8, accs8).statistic)
    rho_r8_direct = float(spearmanr(gaps8, daccs8).statistic)
    rho_r1 = float(spearmanr([aggs[nm]['r1']['gap_mean'] for nm in ckpts], accs1).statistic)
    max_r8_frac = max(accs8)
    max_r8 = max_r8_frac * 16
    max_d8 = max(daccs8) * 16
    mean_acc8 = float(np.mean(accs8)) * 16

    roundtrip_bad = sum(1 for c in cases1 + cases8
                        if TOK.decode(enc(c['prompt']).ids) != c['prompt'])

    if roundtrip_bad or total_det or all_mis >= GAP_TOL or anchor_bad:
        vname = 'TECH-FAIL'
        msg = (f'TECH-FAIL（roundtrip={roundtrip_bad} det_bad={total_det} '
               f'max_mismatch={all_mis:.4f} anchor_bad={anchor_bad}/155）')
        nxt = '禁解读；核查 R=1 复现锚与 hook 快照'
    else:
        vname = verdict_from(rho_r8, max_r8_frac)
        if vname == 'MODULATION-CONFIRMED':
            msg = (f'MODULATION-CONFIRMED（E1：ρ_R8={rho_r8:.4f}≤−0.85 且 max acc(R=8)={max_r8:.0f}/16——'
                   f'强耦合随确立度恢复，调制假说确认）')
            nxt = '三层分解外推边界定量定案；MEMO+理论综合'
        elif vname == 'MODULATION-ABSENT':
            msg = (f'MODULATION-ABSENT（E1：max acc(R=8)={max_r8:.0f}/16≥10 而 '
                   f'|ρ_R8|={abs(rho_r8):.4f}<0.60——确立度抬高耦合不恢复，强耦合颜色域特异）')
            nxt = '签名强耦合标记颜色域；MEMO'
        elif vname == 'AMPLIFY-DEAD':
            msg = (f'AMPLIFY-DEAD（D16：max acc(R=8)={max_r8:.0f}/16<6——增强教学无效）')
            nxt = '调制检验无基座；换模型规模或域；MEMO'
        else:
            msg = (f'MIXED（D16：ρ_R8={rho_r8:.4f} max_r8={max_r8:.0f}/16 mean_r8={mean_acc8:.1f}/16——'
                   f'部分恢复或确立度不足双门之间）')
            nxt = '如实报告 MDE 敏感性；MEMO'

    f6 = ['main', 'step96000', 'step101000', 'step103000', 'step104000', 'step106000']
    frozen6 = {nm: dict(r1_chain1=round(aggs[nm]['r1']['chain1_acc'] * 16),
                        r8_chain1=round(aggs[nm]['r8']['chain1_acc'] * 16),
                        r8_gap=round(aggs[nm]['r8']['gap_mean'], 3))
               for nm in f6 if nm in aggs}

    verdict = dict(verdict=msg, next_step=nxt)
    report = dict(kind='p2o-natlang-amp', phase=3834,
                  prereg='COLOUR_P2O_PYTHIA_NATLANG_AMP_PREREG_v1.md',
                  verdict=verdict, n_ckpt=len(ckpts), n_pair=16, n_amp=N_AMP,
                  smoke=is_smoke,
                  tech=dict(roundtrip_bad=roundtrip_bad, det_bad=total_det,
                            max_mismatch=round(all_mis, 5), gap_tol=GAP_TOL,
                            anchor_bad=anchor_bad,
                            max_r8_chain1=int(max_r8), max_r8_direct=int(max_d8),
                            mean_r8_chain1=round(mean_acc8, 2)),
                  results=dict(rho_gap_acc_r8=round(rho_r8, 4),
                               rho_gap_direct_r8=round(rho_r8_direct, 4),
                               rho_gap_acc_r1=round(rho_r1, 4),
                               frozen6=frozen6),
                  aggs={k: {ra: {kk: round(vv, 4) for kk, vv in v.items()}
                            for ra, v in v2.items()} for k, v2 in aggs.items()},
                  note='R=1 臂与 P2n 归档逐位锚（anchor_bad=0 为门）；gap 口径逐字同 P2n')
    if not is_smoke:
        (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
        (OUT / 'scan_results.jsonl').write_text(
            '\n'.join(json.dumps(r, ensure_ascii=False) for r in all_rows) + '\n', encoding='utf-8')
    print('P2O-VERDICT:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('p2o done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    else:
        main()
