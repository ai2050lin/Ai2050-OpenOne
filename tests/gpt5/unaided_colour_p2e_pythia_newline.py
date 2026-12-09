# -*- coding: utf-8 -*-
"""P2e pythia newline-suppression mechanism (Phase 3824, CPU).

Valley '\n' top-1 at the answer position (P2d EMISSION-STATE-DOMINATED-CHAINPEAK):
is the suppression an "Answer:" question-format prior (format-specific; a
continuation position should rescue colour emission) or a state-wide emission
conservatism (position-independent)? Distribution-level readout at the final
position, single-step (not greedy), over 6 ckpts x 4 prompt arms x 32 chain1
cases. Valleys pre-classified from archived P2c (frozen in prereg).

Verdict (valley ckpts, teach arms): FORMAT-RESCUE / STATE-SUPPRESSION /
SPLIT-VALLEYS (D16) / MIXED-PARTIAL (D16). Calibration anchor: greedy-4-step
rescoring of std_teach must reproduce archived P2c chain1_std scoring 32/32.
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2e_pythia_newline'
OUT.mkdir(parents=True, exist_ok=True)

import torch
from transformers import GPTNeoXForCausalLM
torch.set_num_threads(4)

spec = importlib.util.spec_from_file_location(
    'p2b', REPO / 'tests/gpt5/unaided_colour_p2b_pythia_crystal.py')
P2B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P2B)

TOK = P2B.TOK
COLORS = P2B.COLORS
BASE = P2B.BASE
DEVICE = 'cpu'

CKPTS = ['main', 'step96000', 'step101000', 'step103000', 'step104000', 'step106000']
VALLEYS = ['step96000', 'step101000', 'step103000']   # frozen from archived P2c (chain1_std<0.10)
PEAKS = ['step104000', 'step106000']
TH = dict(rescue=.25, state_gap=.10, state_cap=.30)

# newline id set (GLM-free; GPT-NeoX BPE on pythia): register actual encodings
NL_IDS = set()
for s in ('\n', ' \n', '\n\n'):
    NL_IDS.add(TOK.encode(s, add_special_tokens=False).ids[0])
assert len(NL_IDS) >= 1


def enc(txt):
    return TOK.encode(txt, add_special_tokens=False)


def build_color_ids():
    cid = {}
    for c in COLORS:
        v = set()
        for form in (' ' + c, c):
            e = TOK.encode(form, add_special_tokens=False).ids
            if len(e) == 1:
                v.add(e[0])
        assert v, c
        cid[c] = v
    return cid


def margin(lg, taught, cid):
    best_other = -1e30
    for c, v in cid.items():
        if c == taught:
            continue
        best_other = max(best_other, max(float(lg[i]) for i in v))
    t = max(float(lg[i]) for i in cid[taught])
    return t - best_other


def greedy_first_color(model, ids, cid, max_steps=4):
    seq = list(ids)
    for _ in range(max_steps):
        with torch.no_grad():
            lg = model(torch.tensor([seq])).logits[0, -1]
        nxt = int(lg.argmax())
        for c, v in cid.items():
            if nxt in v:
                return c
        seq = seq + [nxt]
    return None


def classify_top1(lg, cid):
    top1 = int(lg.argmax())
    for c, v in cid.items():
        if top1 in v:
            return 'color', c, top1
    if top1 in NL_IDS:
        return 'nl', TOK.decode([top1]), top1
    return 'other', TOK.decode([top1]), top1


def run_ckpt(ckpt_dir, cases, cid):
    model = GPTNeoXForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.float32).to(DEVICE).eval()
    cells = {k: [] for k in ('std_teach', 'std_wo', 'cont_teach', 'cont_wo')}
    calib_ok = 0
    calib_n = 0
    for case in cases:
        if case['group'] != 'chain1':
            continue
        lines = case['prompt'].split('\n')
        A = lines[0].split()[1]
        filler = lines[1]
        B = case['asked']
        col = case['taught']
        p_std = case['prompt']
        p_std_wo = '\n'.join(lines[1:])
        p_cont = f'The {A} is {col}.\n{filler}\nThe {B} is'
        p_cont_wo = f'{filler}\nThe {B} is'
        # calibration anchor: greedy rescoring of std_teach == archived scoring
        pred = greedy_first_color(model, enc(p_std).ids, cid)
        calib_ok += int(pred == col)
        calib_n += 1
        for name, p in (('std_teach', p_std), ('std_wo', p_std_wo),
                        ('cont_teach', p_cont), ('cont_wo', p_cont_wo)):
            with torch.no_grad():
                lg = model(torch.tensor([enc(p).ids])).logits[0, -1]
            cls, tok_s, _ = classify_top1(lg, cid)
            cells[name].append(dict(cls=cls, tok=tok_s, taught=col,
                m_taught=float(margin(lg, col, cid)),
                nl_logit=float(max(lg[i] for i in NL_IDS)),
                color_mass=float(max(max(float(lg[i]) for i in v) for v in cid.values()))))
    del model
    out = dict(ckpt=ckpt_dir.name, calib=dict(ok=calib_ok, n=calib_n))
    for name, rows in cells.items():
        n = len(rows)
        out[name] = dict(
            color_top1=round(sum(r['cls'] == 'color' for r in rows) / n, 4),
            nl_top1=round(sum(r['cls'] == 'nl' for r in rows) / n, 4),
            other_top1=round(sum(r['cls'] == 'other' for r in rows) / n, 4),
            med_m_taught=round(float(np.median([r['m_taught'] for r in rows])), 4),
            med_nl_logit=round(float(np.median([r['nl_logit'] for r in rows])), 4),
            med_color_mass=round(float(np.median([r['color_mass'] for r in rows])), 4), n=n)
    return out


def main():
    cases = P2B.build_cases()
    rts = [TOK.decode(enc(c['prompt']).ids) == c['prompt'] for c in cases[:5]]
    assert all(rts), rts
    cid = build_color_ids()
    out_lines = []
    for name in CKPTS:
        r = run_ckpt(BASE / name, cases, cid)
        out_lines.append(json.dumps(r, ensure_ascii=False))
        print(json.dumps(r, ensure_ascii=False), flush=True)
    res = [json.loads(s) for s in out_lines]
    by = {r['ckpt']: r for r in res}
    # 一致性锚（TECH-FAIL 门）：各 ckpt 贪心复算 ok 数 == P2c 归档 chain1_std ok 数（逐 ckpt 逐位）
    p2c = {json.loads(s)['ckpt']: json.loads(s) for s in
           (REPO / 'tests/gpt5/result/unaided_colour_p2c_pythia_oscmech/scan_results.jsonl').read_text(encoding='utf-8').splitlines()}
    calib_bad = [r['ckpt'] for r in res if r['calib']['ok'] != p2c[r['ckpt']]['chain1_std']['ok']]
    # 主判（谷 ckpt、teach 臂）
    diffs = [by[v]['cont_teach']['color_top1'] - by[v]['std_teach']['color_top1'] for v in VALLEYS]
    mean_diff = round(float(np.mean(diffs)), 4)
    valley_both_low = all(max(by[v]['std_teach']['color_top1'], by[v]['cont_teach']['color_top1']) < TH['state_cap'] for v in VALLEYS)
    if calib_bad:
        verdict = dict(verdict=f'TECH-FAIL（一致性锚失败：{calib_bad}）', next_step='禁解读；核查材料/计分')
    elif mean_diff >= TH['rescue']:
        verdict = dict(verdict=f'FORMAT-RESCUE（谷 color_top1 std→cont mean_diff={mean_diff}≥{TH["rescue"]}；\'\\n\' 压制=Answer: 格式先验，R-MET-55 第三例；E1 剖面）',
            next_step='问句格式参与发射竞争：格式×位置正交第三臂分摊；写入 MEMO')
    elif abs(mean_diff) < TH['state_gap'] and valley_both_low:
        verdict = dict(verdict=f'STATE-SUPPRESSION（谷 mean_diff={mean_diff}<{TH["state_gap"]} 且两位置 color_top1 均<{TH["state_cap"]}；发射态整体保守化，P2d 强化；E1 剖面）',
            next_step='谷=发射态收尾保守沉默（非格式特异）：与 P2d EMISSION-STATE 判决合并')
    elif sum(1 for d in diffs if d >= TH['rescue']) not in (0, len(VALLEYS)):
        verdict = dict(verdict=f'SPLIT-VALLEYS（谷内分化 diffs={diffs}；谷=异质态需逐谷分型，D16）',
            next_step='按 rescue/非 rescue 谷分型后比较发射剖面')
    else:
        verdict = dict(verdict=f'MIXED-PARTIAL（mean_diff={mean_diff}；valley_both_low={valley_both_low}，D16）',
            next_step='升样本量或加第三格式臂')
    # 副报：nl-color gap 与 chain1_std acc 的 Spearman（6 ckpt）
    gap = [by[c]['std_teach']['med_nl_logit'] - by[c]['std_teach']['med_color_mass'] for c in CKPTS]
    acc = [p2c[c]['chain1_std']['acc'] for c in CKPTS]
    from scipy.stats import spearmanr
    rho = round(float(spearmanr(gap, acc).statistic), 4)
    report = dict(kind='p2e-newline', phase=3824, ckpts=CKPTS, valleys=VALLEYS, peaks=PEAKS,
        prereg='COLOUR_P2E_PYTHIA_NEWLINE_PREREG_v1.md',
        verdict=verdict, mean_diff=mean_diff, diffs=dict(zip(VALLEYS, [round(d, 4) for d in diffs])),
        nl_gap_spearman_vs_chain1acc=dict(gap=gap, acc=acc, rho=rho),
        calib_bad=calib_bad, th=TH,
        note='cont 与 std 同时改变格式与读取窗（P2b 已证 cont 格式迁移）；救援效应不区分格式/位置（如实并列）')
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT / 'scan_results.jsonl').write_text('\n'.join(out_lines) + '\n', encoding='utf-8')
    print('P2E-VERDICT:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('p2e done ->', OUT / 'scan_results.jsonl', flush=True)


if __name__ == '__main__':
    main()
