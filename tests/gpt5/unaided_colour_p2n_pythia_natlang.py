# -*- coding: utf-8 -*-
"""P2n pythia natural-language minimal replication (Phase 3833, CPU).

Question: the 3-layer decomposition (KV carries content / prior drives
emission / geometry is a passive imprint) was established in the colour
micro-domain (pseudowords + colour words). Does the core quantitative
signature generalize to real natural-language words? Replace colour words
with real material nouns ("is made of X") and object nouns, keep the P2b
task skeleton, and test across all 155 ckpts:
  - main: rho(lens gap('\n' - best material), chain1 acc)  [P2e: -0.986]
  - secondary: rho(chain1 acc, taught-material logit)      [P2d: 0.88]

Prereg: COLOUR_P2N_PYTHIA_NATLANG_PREREG_v1 (judgment tree frozen there).
Usage: python unaided_colour_p2n_pythia_natlang.py [selftest|smoke]
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2n_pythia_natlang'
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
SEED = 2026120818
N_PAIRS = 16
GAP_TOL = 0.05
MATERIALS = 'bone iron glass paper stone wood canvas metal brick straw bamboo leather'.split()
OBJECTS = ('box ring book shoe lamp chair plate spoon towel basket mirror clock brush bottle '
           'glove button candle ladder whistle needle hammer pillow anchor barrel bucket cabinet '
           'carrot castle chapel feather paddle fountain').split()
ASK_PRE = 'Question: What is the most typical material of the'


def enc(txt):
    return P2E.enc(txt)


def mat_ids():
    out = []
    for m in MATERIALS:
        e = TOK.encode(' ' + m, add_special_tokens=False)
        assert len(e) == 1, (m, e)
        out.append(e.ids[0])
    assert len(set(out)) == len(MATERIALS)
    return out


def build_cases():
    rng = np.random.default_rng(SEED)
    objs = list(OBJECTS)
    assert len(objs) == 2 * N_PAIRS
    pairs = [(objs[2 * i], objs[2 * i + 1]) for i in range(N_PAIRS)]
    taught = [MATERIALS[int(rng.integers(0, len(MATERIALS)))] for _ in pairs]
    cases = []
    for g in ('base', 'direct', 'chain1'):
        for pi, (A, B) in enumerate(pairs):
            mat = taught[pi]
            s_teach = f'The {A} is made of {mat}.'
            s_rel = f'The {B} is made of the same material as the {A}.'
            s_dir = f'The {B} is made of {mat}.'
            s_fill = P2B.FILL[pi % 2]
            if g == 'base':
                sents = []
            elif g == 'direct':
                sents = [s_teach, s_fill, s_dir]
            else:
                sents = [s_teach, s_fill, s_rel]
            prompt = (''.join(s + '\n' for s in sents) + f'{ASK_PRE} {B}? Answer:')
            cases.append(dict(group=g, pair=pi, taught=mat, asked=B, prompt=prompt))
    return cases


def greedy_mat(model, seq, mids, max_steps=4):
    for _ in range(max_steps):
        with torch.no_grad():
            lg = model(torch.tensor([seq])).logits[0, -1]
        nxt = int(lg.argmax())
        if nxt in mids:
            return nxt, lg
        seq = seq + [nxt]
    return None, lg


def verdict_from(rho_gap, rho_emit, max_direct, max_chain):
    """Lazy single-branch message (P2k lesson)."""
    if rho_gap <= -0.85 and rho_emit >= 0.85:
        return 'REPLICATION-STRONG'
    if rho_gap <= -0.60:
        return 'REPLICATION-PARTIAL'
    if -0.60 < rho_gap < 0.60:
        return 'DOMAIN-DECORRELATED'
    return 'MIXED'


# ---------- selftest ----------

def selftest():
    # 1) case build: structure, roundtrip, taught in pool
    cases = build_cases()
    assert len(cases) == 3 * N_PAIRS
    ch = [c for c in cases if c['group'] == 'chain1']
    di = [c for c in cases if c['group'] == 'direct']
    assert len(ch) == len(di) == N_PAIRS
    for c in cases:
        assert c['taught'] in MATERIALS and c['asked'] in OBJECTS
        rt = TOK.decode(enc(c['prompt']).ids)
        assert rt == c['prompt'], (c['prompt'], rt)
    assert ch[0]['prompt'].endswith('? Answer:')
    assert '\n' in ch[0]['prompt']
    # 2) mat ids unique single tokens
    mids = mat_ids()
    assert len(mids) == 12
    # 3) greedy scorer: immediate hit / never hit
    class FakeOut:
        def __init__(self, v):
            self.logits = torch.tensor(v[None][None])  # (1,1,V) like real model
    class FakeModel:
        def __init__(self, seq_logits):
            self.sl = seq_logits
        def __call__(self, t):
            idx = len(t[0]) - 1
            return FakeOut(self.sl[min(idx, len(self.sl) - 1)][None])
    # step0 argmax hits ' bone' id -> classified at first step
    bone_id = TOK.encode(' bone', add_special_tokens=False).ids[0]
    lg0 = np.zeros(bone_id + 1, dtype=np.float32)
    lg0[bone_id] = 10.0
    got, _ = greedy_mat(FakeModel([lg0]), [1, 2, 3], set(mids))
    assert got == bone_id, got
    # never hit: argmax always a junk token
    lg1 = np.zeros_like(lg0)
    lg1[7] = 5.0
    got2, _ = greedy_mat(FakeModel([lg1, lg1, lg1, lg1, lg1]), [1, 2, 3], set(mids))
    assert got2 is None, got2
    # 4) ln identity (decompose math): gap_full == std + gain + beta
    rng = np.random.default_rng(7)
    d = 64
    x = rng.normal(0, 3, d)
    gamma = rng.normal(1, .3, d).clip(.1)
    beta = rng.normal(0, .5, d)
    dW = rng.normal(0, 1, d)
    xhat = (x - x.mean()) / x.std()
    gap_full = float((gamma * xhat + beta) @ dW)
    recomp = float(xhat @ dW) + float(((gamma - 1.0) * xhat) @ dW) + float(beta @ dW)
    assert abs(gap_full - recomp) < 1e-8
    # 5) verdict tree branches (lazy, single return)
    assert verdict_from(-0.95, 0.90, 16, 12) == 'REPLICATION-STRONG'
    assert verdict_from(-0.70, 0.40, 16, 12) == 'REPLICATION-PARTIAL'
    assert verdict_from(-0.10, 0.90, 16, 12) == 'DOMAIN-DECORRELATED'
    assert verdict_from(0.90, 0.90, 16, 12) == 'MIXED'
    print('P2N-SELFTEST-OK')


# ---------- main ----------

def run_ckpt(ckpt_dir, cases, mids, nl_id, W_all_needed=True):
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
        if ci == 0:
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
        mis = abs(recomp - gap_full)
        max_mis = max(max_mis, mis)
        rows.append(dict(ckpt=ckpt_dir.name, ci=ci, group=case['group'], pair=case['pair'],
                         taught=case['taught'], emitted=TOK.decode([emitted]) if emitted else None,
                         ok=int(emitted == TOK.encode(' ' + case['taught'], add_special_tokens=False).ids[0]),
                         top1=top1_a, best_m=best_m, gap_full=round(gap_full, 4),
                         lg_taught=round(float(lg_a[TOK.encode(' ' + case['taught'], add_special_tokens=False).ids[0]]), 4),
                         mismatch=round(mis, 5)))
    del model
    return rows, bad_det, max_mis


def main():
    from scipy.stats import spearmanr
    cases = build_cases()
    mids = mat_ids()
    mid2w = {TOK.encode(' ' + m, add_special_tokens=False).ids[0]: m for m in MATERIALS}
    nl_id = TOK.encode('\n', add_special_tokens=False).ids
    assert len(nl_id) == 1, nl_id
    nl_id = nl_id[0]

    # ckpt list from P2b archive (same 155 as P2i)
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

    all_rows = []
    total_det, all_mis = 0, 0.0
    for nm in ckpts:
        rows, bad_det, max_mis = run_ckpt(BASE / nm, cases, mids, nl_id)
        total_det += bad_det
        all_mis = max(all_mis, max_mis)
        all_rows.extend(rows)
        agg = {g: sum(r['ok'] for r in rows if r['group'] == g)
               for g in ('direct', 'chain1')}
        gm = float(np.mean([r['gap_full'] for r in rows]))
        print(json.dumps(dict(ckpt=nm, det=bad_det, mis=round(max_mis, 4),
                              direct_ok=agg['direct'], chain1_ok=agg['chain1'],
                              gap_mean=round(gm, 3)), ensure_ascii=False), flush=True)

    # per-ckpt aggregates
    aggs = {}
    for nm in ckpts:
        rs = [r for r in all_rows if r['ckpt'] == nm]
        aggs[nm] = dict(
            gap_mean=float(np.mean([r['gap_full'] for r in rs])),
            lg_taught_mean=float(np.mean([r['lg_taught'] for r in rs if r['group'] == 'chain1'])),
            direct_acc=sum(r['ok'] for r in rs if r['group'] == 'direct') / 16.0,
            chain1_acc=sum(r['ok'] for r in rs if r['group'] == 'chain1') / 16.0)

    gaps = [aggs[nm]['gap_mean'] for nm in ckpts]
    accs = [aggs[nm]['chain1_acc'] for nm in ckpts]
    emits = [aggs[nm]['lg_taught_mean'] for nm in ckpts]
    daccs = [aggs[nm]['direct_acc'] for nm in ckpts]

    max_direct = max(daccs) * 16
    max_chain = max(accs) * 16
    rho_gap = float(spearmanr(gaps, accs).statistic)
    rho_emit = float(spearmanr(accs, emits).statistic)

    roundtrip_bad = sum(1 for c in cases if TOK.decode(enc(c['prompt']).ids) != c['prompt'])
    mat_gate = (len(mids) == 12)

    if roundtrip_bad or total_det or all_mis >= GAP_TOL or not mat_gate:
        vname = 'TECH-FAIL'
        msg = (f'TECH-FAIL（roundtrip={roundtrip_bad} det_bad={total_det} '
               f'max_mismatch={all_mis:.4f} mat_pool={mat_gate}）')
        nxt = '禁解读；核查 hook/ln 语义/材料编码'
    elif max_direct < 10 or max_chain < 4:
        vname = 'MATERIAL-DEAD'
        msg = (f'MATERIAL-DEAD（D16：max direct acc={max_direct:.0f}/16 <10 或 '
               f'max chain1 acc={max_chain:.0f}/16 <4——材料不成立）')
        nxt = 'ρ 禁解读；换材料或换模型规模'
    else:
        vname = verdict_from(rho_gap, rho_emit, max_direct, max_chain)
        if vname == 'REPLICATION-STRONG':
            msg = (f'REPLICATION-STRONG（E1：ρ(gap,chain1 acc)={rho_gap:.4f}≤−0.85 且 '
                   f'ρ(acc,taught logit)={rho_emit:.4f}≥0.85——颜色域双签名在自然语言域同向复现）')
            nxt = '理论外推成立；写入理论综合外推节；MEMO'
        elif vname == 'REPLICATION-PARTIAL':
            msg = (f'REPLICATION-PARTIAL（E1：ρ(gap,acc)={rho_gap:.4f}≤−0.60，'
                   f'发射态 ρ={rho_emit:.4f} 未达 0.85）')
            nxt = '签名部分外推；如实报告差异；MEMO'
        elif vname == 'DOMAIN-DECORRELATED':
            msg = (f'DOMAIN-DECORRELATED（E1：|ρ(gap,acc)|={abs(rho_gap):.4f}<0.60——'
                   f'gap 签名为颜色域特异，外推失败）')
            nxt = '理论范围收窄为颜色微域；MEMO'
        else:
            msg = (f'MIXED（D16：ρ(gap,acc)={rho_gap:.4f} ρ(acc,emit)={rho_emit:.4f} '
                   f'可能同号反转或部分达标）')
            nxt = '如实报告；禁强解释；MEMO'

    # descriptive cross-domain profile: frozen6
    f6 = ['main', 'step96000', 'step101000', 'step103000', 'step104000', 'step106000']
    frozen6 = {nm: dict(gap=round(aggs[nm]['gap_mean'], 3),
                        chain1_ok=round(aggs[nm]['chain1_acc'] * 16),
                        direct_ok=round(aggs[nm]['direct_acc'] * 16))
               for nm in f6 if nm in aggs}
    # descriptive: gap series corr with colour-domain gap (P2i archive)
    rho_xdom = None
    try:
        pi = [json.loads(s) for s in
              (REPO / 'tests/gpt5/result/unaided_colour_p2i_pythia_lngap/scan_results.jsonl')
              .read_text(encoding='utf-8').splitlines()]
        cg = {}
        for r in pi:
            cg.setdefault(r['ckpt'], []).append(r['gap_full'])
        cg = {k: float(np.mean(v)) for k, v in cg.items()}
        common = [nm for nm in ckpts if nm in cg]
        if len(common) >= 20:
            rho_xdom = round(float(spearmanr([aggs[nm]['gap_mean'] for nm in common],
                                             [cg[nm] for nm in common]).statistic), 4)
    except FileNotFoundError:
        pass

    verdict = dict(verdict=msg, next_step=nxt)
    report = dict(kind='p2n-natlang', phase=3833,
                  prereg='COLOUR_P2N_PYTHIA_NATLANG_PREREG_v1.md',
                  verdict=verdict, n_ckpt=len(ckpts), n_pair=16,
                  smoke=is_smoke,
                  tech=dict(roundtrip_bad=roundtrip_bad, det_bad=total_det,
                            max_mismatch=round(all_mis, 5), gap_tol=GAP_TOL,
                            mat_pool=mat_gate, max_direct=int(max_direct),
                            max_chain=int(max_chain)),
                  results=dict(rho_gap_acc=round(rho_gap, 4),
                               rho_acc_emit=round(rho_emit, 4),
                               rho_direct_acc_gap=round(float(spearmanr(gaps, daccs).statistic), 4),
                               rho_xdomain_gap_colour=rho_xdom,
                               frozen6=frozen6),
                  aggs={k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in aggs.items()},
                  materials=MATERIALS,
                  note='gap=lg(\'\\n\')−max_m lg(\' m\') 于末位（\' Answer:\' 后）；acc=多步贪心首个物质 token==taught；'
                       '域差异（color→material 先验通道不同）是实验对象的一部分')
    if not is_smoke:
        (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
        (OUT / 'scan_results.jsonl').write_text(
            '\n'.join(json.dumps(r, ensure_ascii=False) for r in all_rows) + '\n', encoding='utf-8')
    print('P2N-VERDICT:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('p2n done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    else:
        main()
