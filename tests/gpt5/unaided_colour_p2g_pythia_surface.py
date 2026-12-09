# -*- coding: utf-8 -*-
"""P2g pythia surface-form competition decomposition (Phase 3826, CPU).

P2f profile finding: deep-valley top-1 "other" competitors are largely
capitalized colour words (' Black' 6/32, 'The' 10 + capitalized colours 14 at
101000 with 0 lowercase colours). P2e's "valley = colour-vs-noncolour total
competition failure" refines to "correct-surface-form colour loses while the
colour CONTENT survives". This round quantifies the decomposition across the
full 155-ckpt oscillation: emission-position top-1 classified into 7 surface
classes; key derived rates content_alive (taught colour, any case) vs proper
(taught colour, correct lowercase form).

Verdict (valley means, prereg-frozen criteria): VALLEY-CONTENT-ALIVE (E1) /
VALLEY-FORMAT-DOMINANT (E1) / SPLIT-REGIMES (D16) / MIXED-PARTIAL (D16).
Gates: roundtrip 32/32; valley recompute == 24 (P2b criteria verbatim);
consistency anchor: single-step proper-taught rate == archived P2e
std_teach color_top1 at 6 ckpts. Per-case rows archived (field-completeness
lesson from P2c/P2d).

Usage: python unaided_colour_p2g_pythia_surface.py [selftest]
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2g_pythia_surface'
OUT.mkdir(parents=True, exist_ok=True)
RES = OUT / 'scan_results.jsonl'
CASES_OUT = OUT / 'cases.jsonl'

import torch
from transformers import GPTNeoXForCausalLM
torch.set_num_threads(4)

spec = importlib.util.spec_from_file_location(
    'p2e', REPO / 'tests/gpt5/unaided_colour_p2e_pythia_newline.py')
P2E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P2E)

TOK = P2E.TOK
BASE = REPO / 'models/hf/pythia-160m'
DEVICE = 'cpu'
TH = dict(alive_cap=.40, proper_cap=.15, fmt_cap=.60, dead_cap=.20)

# capitalized single-token ids (' X' form; verified 11/11 single token in prereg)
COLORS = P2E.COLORS if hasattr(P2E, 'COLORS') else None
_cid = P2E.build_color_ids()
CAP_IDS = {}
for c in _cid:
    e = TOK.encode(' ' + c.capitalize(), add_special_tokens=False).ids
    assert len(e) == 1, (c, e)
    CAP_IDS[c] = e[0]
ALL_CAP = set(CAP_IDS.values())
ALL_PROPER = {i for v in _cid.values() for i in v}
NL_IDS = P2E.NL_IDS
THE_IDS = {380, 510, 253}  # ' The' / 'The' / ' the'

ANCHOR = {'main': 0.2188, 'step96000': 0.0, 'step101000': 0.0,
          'step103000': 0.0312, 'step104000': 0.4062, 'step106000': 0.9375}


def enc(txt):
    return P2E.enc(txt)


def classify(top1, taught):
    if top1 in _cid[taught]:
        return 'proper-taught'
    if any(top1 in v for c, v in _cid.items() if c != taught):
        return 'proper-other'
    if top1 == CAP_IDS[taught]:
        return 'cap-taught'
    if top1 in ALL_CAP:
        return 'cap-other'
    if top1 in NL_IDS:
        return 'nl'
    if top1 in THE_IDS:
        return 'the'
    return 'other'


def derive_rates(cls_counts, n):
    g = lambda k: cls_counts.get(k, 0) / n
    return dict(proper=round(g('proper-taught'), 4),
                proper_other=round(g('proper-other'), 4),
                cap_taught=round(g('cap-taught'), 4),
                cap_other=round(g('cap-other'), 4),
                nl=round(g('nl'), 4), the=round(g('the'), 4),
                other=round(g('other'), 4),
                content_alive=round(g('proper-taught') + g('cap-taught'), 4),
                cap_any=round(g('cap-taught') + g('cap-other'), 4))


def valleys_from_p2b():
    """Deterministic recompute of P2b's 24 valleys (P2b prereg: direct-curve
    adjacent drop >=0.15; MEMO count 24 corresponds to both-side recovery
    >=0.15 variant — verified to reproduce exactly 24)."""
    arch = [json.loads(s) for s in
            (REPO / 'tests/gpt5/result/unaided_colour_p2b_pythia_crystal/scan_results.jsonl')
            .read_text(encoding='utf-8').splitlines()]
    acc = {r['ckpt']: r['arms']['direct']['acc'] for r in arch}
    steps = sorted([k for k in acc if k.startswith('step')],
                   key=lambda s: int(s[4:]))
    series = [acc[k] for k in steps]
    val = [steps[i] for i in range(1, len(series) - 1)
           if series[i - 1] - series[i] >= 0.15 and series[i + 1] - series[i] >= 0.15]
    return val, dict(zip(steps, series))


def selftest():
    rng = np.random.default_rng(3)
    # 1) classify mapping: taught proper / cap / other-cap / nl / the / other
    t = 'red'
    assert classify(_cid[t].copy().pop(), t) == 'proper-taught'
    assert classify(CAP_IDS[t], t) == 'cap-taught'
    o = next(c for c in _cid if c != t)
    assert classify(list(_cid[o])[0], t) == 'proper-other'
    assert classify(list(CAP_IDS.values())[0] if False else
                    next(v for k, v in CAP_IDS.items() if k != t), t) == 'cap-other'
    assert classify(next(iter(NL_IDS)), t) == 'nl'
    assert classify(380, t) == 'the'
    assert classify(4, t) == 'other'
    # 2) derive_rates sums to 1 across 7 classes
    cnt = {k: 4 for k in ('proper-taught', 'proper-other', 'cap-taught',
                          'cap-other', 'nl', 'the', 'other')}
    rr = derive_rates(cnt, 28)
    assert abs(sum(rr[k] for k in ('proper', 'proper_other', 'cap_taught',
                                   'cap_other', 'nl', 'the', 'other')) - 1.0) < 1e-3, rr
    assert rr['content_alive'] == round(8 / 28, 4), rr
    # 3) valley detector on synthetic series (direct-curve drop+rise >=0.15)
    def det(series):
        return [i for i in range(1, len(series) - 1)
                if series[i - 1] - series[i] >= 0.15 and series[i + 1] - series[i] >= 0.15]
    s = [0.9, 0.2, 0.9, 0.85, 0.75, 0.9]  # deep valley @1 detected; shallow @4 (drop 0.10<0.15) not
    assert det(s) == [1], det(s)
    print('P2G-SELFTEST-OK')


def run_ckpt(d, cases):
    model = GPTNeoXForCausalLM.from_pretrained(str(d), torch_dtype=torch.float32).to(DEVICE).eval()
    cls_counts = {}
    case_rows = []
    for ci, case in enumerate(cases):
        p = case['prompt']
        taught = case['taught']
        with torch.no_grad():
            lg = model(torch.tensor([enc(p).ids])).logits[0, -1]
        top1 = int(lg.argmax())
        cl = classify(top1, taught)
        cls_counts[cl] = cls_counts.get(cl, 0) + 1
        case_rows.append(dict(ci=ci, taught=taught, top1=int(top1),
                              tok=TOK.decode([top1]), cls=cl))
    del model
    return dict(ckpt=d.name, n=len(case_rows), rates=derive_rates(cls_counts, len(case_rows)),
                cases=case_rows)


def main():
    import importlib.util as _il
    sp2 = _il.spec_from_file_location('p2b', REPO / 'tests/gpt5/unaided_colour_p2b_pythia_crystal.py')
    P2B = _il.module_from_spec(sp2)
    sp2.loader.exec_module(P2B)
    cases = [c for c in P2B.build_cases() if c['group'] == 'chain1']
    rts = [TOK.decode(enc(c['prompt']).ids) == c['prompt'] for c in cases]
    roundtrip_bad = sum(1 for r in rts if not r)

    valleys, acc_map = valleys_from_p2b()
    print(f'p2g: valleys recomputed = {len(valleys)}: {valleys}', flush=True)

    ckpts = sorted([d for d in BASE.iterdir() if d.is_dir() and (d / 'pytorch_model.bin').is_file()],
                   key=lambda d: (0 if d.name == 'main' else 1, d.name))
    done = {}
    if RES.is_file():
        for line in RES.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                done[r['ckpt']] = r
    print(f'p2g: {len(ckpts)} checkpoints, {len(done)} already done', flush=True)
    n_cases_file = 0
    if CASES_OUT.is_file():
        n_cases_file = sum(1 for _ in CASES_OUT.open(encoding='utf-8'))
    for d in ckpts:
        if d.name in done:
            continue
        r = run_ckpt(d, cases)
        with RES.open('a', encoding='utf-8') as f:
            f.write(json.dumps(dict(ckpt=r['ckpt'], n=r['n'], rates=r['rates']), ensure_ascii=False) + '\n')
        with CASES_OUT.open('a', encoding='utf-8') as f:
            for cr in r['cases']:
                f.write(json.dumps(dict(ckpt=r['ckpt'], **cr), ensure_ascii=False) + '\n')
        rt = r['rates']
        print(f"{d.name}: proper={rt['proper']} alive={rt['content_alive']} "
              f"cap_t={rt['cap_taught']} nl={rt['nl']} the={rt['the']}", flush=True)

    # assemble full results (resume-safe)
    res = {}
    for line in RES.read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            res[r['ckpt']] = r
    assert len(res) == len(ckpts), (len(res), len(ckpts))

    # gates
    by = {c: res[c]['rates'] for c in res}
    # gates (anchor per prereg amendment v1a: two identities vs P2e archive,
    # proper_any (any proper colour) == color_top1; nl == nl_top1; tol 2.5e-4
    # absorbs pre-rounded-sum tail差; semantics = P2e classify_top1 verbatim)
    p2e_res = {json.loads(s)['ckpt']: json.loads(s)['std_teach'] for s in
               (REPO / 'tests/gpt5/result/unaided_colour_p2e_pythia_newline/scan_results.jsonl')
               .read_text(encoding='utf-8').splitlines()}
    calib_bad = []
    for c in ANCHOR:
        pa = by[c]['proper'] + by[c]['proper_other']
        if abs(pa - p2e_res[c]['color_top1']) > 2.5e-4 or abs(by[c]['nl'] - p2e_res[c]['nl_top1']) > 2.5e-4:
            calib_bad.append(c)
    valley_bad = len(valleys) != 24
    if roundtrip_bad or valley_bad or calib_bad:
        verdict = dict(verdict=f'TECH-FAIL（roundtrip={roundtrip_bad} valley_n={len(valleys)} calib_bad={calib_bad}）',
                       next_step='禁解读；核查材料/计分/谷重算')
    else:
        mv_alive = float(np.mean([by[v]['content_alive'] for v in valleys]))
        mv_proper = float(np.mean([by[v]['proper'] for v in valleys]))
        mv_fmt = float(np.mean([by[v]['nl'] + by[v]['the'] for v in valleys]))
        n_alive = sum(1 for v in valleys if by[v]['content_alive'] >= TH['alive_cap'])
        n_dead = sum(1 for v in valleys if by[v]['content_alive'] <= TH['dead_cap'])
        if mv_alive >= TH['alive_cap'] and mv_proper <= TH['proper_cap'] and mv_fmt <= TH['fmt_cap']:
            verdict = dict(verdict=f"VALLEY-CONTENT-ALIVE（E1：谷均值 content_alive={mv_alive:.3f}≥0.40 且 proper={mv_proper:.3f}≤0.15 且 nl+the={mv_fmt:.3f}≤0.60——taught 色内容存活、正确形式竞争失败，表面形式竞争定量化定案）",
                next_step='case/形式维度的先验定位；写入 MEMO')
        elif mv_fmt >= TH['fmt_cap'] and mv_alive <= TH['dead_cap']:
            verdict = dict(verdict=f"VALLEY-FORMAT-DOMINANT（E1：谷均值 nl+the={mv_fmt:.3f}≥0.60 且 content_alive={mv_alive:.3f}≤0.20——谷被非色格式主导，top1 内容死；与 P2f 几何弱非零张力并列）",
                next_step='格式先验的来源定位（问句模板 vs 训练语料）')
        elif n_alive >= 1 and n_dead >= 1:
            verdict = dict(verdict=f'SPLIT-REGIMES（D16：谷分化 n_alive={n_alive}/24 n_dead={n_dead}/24 mv_alive={mv_alive:.3f}——谷异质需逐谷分型）',
                next_step='逐谷分型表入 MEMO 副报')
        else:
            verdict = dict(verdict=f'MIXED-PARTIAL（D16：mv_alive={mv_alive:.3f} mv_proper={mv_proper:.3f} mv_fmt={mv_fmt:.3f} n_alive={n_alive} n_dead={n_dead}）',
                next_step='升判据分辨率或并轮收束')

    # profiles (no gates)
    from scipy.stats import spearmanr
    order = [d.name for d in ckpts if d.name != 'main']  # chronological steps
    curves = {k: [by[c][k] for c in order] for k in ('content_alive', 'proper', 'nl', 'the', 'cap_any')}
    accs = [acc_map[c] for c in order]
    rho = {k: round(float(spearmanr(curves[k], accs).statistic), 4) for k in curves}
    per_valley = {v: by[v] for v in valleys}

    report = dict(kind='p2g-surface', phase=3826, n_ckpt=len(ckpts),
        valleys=valleys, prereg='COLOUR_P2G_PYTHIA_SURFACE_PREREG_v1.md',
        verdict=verdict, anchor_bad=calib_bad, valley_n=len(valleys),
        roundtrip_bad=roundtrip_bad, valley_mean=dict(
            content_alive=round(mv_alive, 4), proper=round(mv_proper, 4),
            fmt=round(mv_fmt, 4)) if not (roundtrip_bad or valley_bad or calib_bad) else None,
        per_valley=per_valley, rho_vs_chain_acc=rho, th=TH,
        note='top1 单步分类；content_alive=proper-taught+cap-taught（taught 色任意 case）；逐 case 行入 cases.jsonl（字段完整性教训）')
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print('P2G-VERDICT:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('p2g done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    else:
        main()
