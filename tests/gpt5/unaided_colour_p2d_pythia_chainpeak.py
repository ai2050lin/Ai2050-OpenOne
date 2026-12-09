# -*- coding: utf-8 -*-
"""P2d pythia chain-peak decomposition (Phase 3821, CPU).

chain2 failure decomposition: probe-position retrieval vs answer-position emission.
Materials imported from P2b module (bitwise identical, R-MET-55).
Prereg: COLOUR_P2D_PYTHIA_CHAINPEAK_PREREG_v1.md
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2d_pythia_chainpeak'
OUT.mkdir(parents=True, exist_ok=True)

import torch
from transformers import GPTNeoXForCausalLM

spec = importlib.util.spec_from_file_location(
    'p2b', REPO / 'tests/gpt5/unaided_colour_p2b_pythia_crystal.py')
P2B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P2B)

TOK = P2B.TOK
COLORS = P2B.COLORS
BASE = P2B.BASE
DEVICE = 'cpu'

CKPTS = ['main', 'step25000', 'step32000', 'step65000',
         'step96000', 'step101000', 'step106000']

ANCHOR = {'main': dict(chain2=0.0938, chain1=0.2188)}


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


def margins(lg, cid):
    return {c: max(float(lg[i]) for i in v) for c, v in cid.items()}


def rank_of(vals, taught):
    order = sorted(vals, key=lambda k: -vals[k])
    return order.index(taught) + 1


def top1_token(lg, TOK):
    return TOK.decode([int(lg.argmax())])


def is_color_top1(lg, cid):
    nxt = int(lg.argmax())
    return any(nxt in v for v in cid.values())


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


def parse_chain2(case):
    """chain2 prompt: teach / filler / rel1 / filler2 / rel2 / question.
    probe = cut rel2 line at 'The C has the same color as the '."""
    lines = case['prompt'].split('\n')
    assert lines[4].startswith('The ') and ' has the same color as the ' in lines[4], lines[4]
    probe_prompt = '\n'.join(lines[:4]) + '\n' + lines[4][:lines[4].rindex(' ')]
    return probe_prompt


def run_ckpt(ckpt_dir, cases, cid):
    model = GPTNeoXForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.float32).to(DEVICE).eval()
    res = dict(ckpt=ckpt_dir.name, rows=[])
    for case in cases:
        g = case['group']
        if g not in ('chain2', 'chain1'):
            continue
        taught = case['taught']
        prompt = case['prompt']
        if g == 'chain2':
            probe_prompt = parse_chain2(case)
        else:
            # chain1: probe = cut rel line 'The B has the same color as the '
            lines = prompt.split('\n')
            probe_prompt = '\n'.join(lines[:2]) + '\n' + lines[2][:lines[2].rindex(' ')]
        ids = enc(prompt).ids
        pids = enc(probe_prompt).ids
        with torch.no_grad():
            lg_ans = model(torch.tensor([ids])).logits[0, -1]
            lg_probe = model(torch.tensor([pids])).logits[0, -1]
        va = margins(lg_ans, cid)
        vp = margins(lg_probe, cid)
        pred = greedy_first_color(model, ids, cid)
        row = dict(g=g, taught=taught, pred=pred,
                   ok=int(pred == taught),
                   rank_probe=rank_of(vp, taught),
                   rank_ans=rank_of(va, taught),
                   probe_top1_color=int(is_color_top1(lg_probe, cid)),
                   ans_top1=top1_token(lg_ans, TOK),
                   margin_ans=round(va[taught] - max(v for c, v in va.items() if c != taught), 4))
        res['rows'].append(row)
    del model
    return res


def summarize(ckpt, rows):
    out = dict(ckpt=ckpt)
    for g in ('chain2', 'chain1'):
        rs = [r for r in rows if r['g'] == g]
        ok = sum(r['ok'] for r in rs)
        n = len(rs)
        out[g] = dict(acc=round(ok / n, 4), ok=ok, n=n,
                      probe_rank1_frac=round(float(np.mean([r['rank_probe'] == 1 for r in rs])), 4),
                      none=sum(r['pred'] is None for r in rs))
        fails = [r for r in rs if not r['ok']]
        if fails:
            n_retr = sum(r['rank_probe'] > 1 for r in fails)
            n_emit = sum(r['rank_probe'] == 1 and r['rank_ans'] == 1 and not r.get('_ans_color', True) for r in fails)
            # ans_top1 not a color word -> emission competition loss
            n_emit = sum(r['rank_probe'] == 1 and r['rank_ans'] == 1 and r['ans_top1'] not in COLORS
                         and (' ' + r['ans_top1']).strip() not in COLORS for r in fails)
            n_sel = len(fails) - n_retr - n_emit
            out[g]['fail_split'] = dict(retrieval=n_retr, emission=n_emit, select=n_sel, total=len(fails))
        else:
            out[g]['fail_split'] = None
    return out


def main():
    cases = P2B.build_cases()
    rts = [TOK.decode(enc(c['prompt']).ids) == c['prompt'] for c in cases[:5]]
    assert all(rts), rts
    cid = build_color_ids()
    # syntax check of probe parse on 3 cases
    for g in ('chain1', 'chain2'):
        c0 = next(c for c in cases if c['group'] == g)
        pp = parse_chain2(c0) if g == 'chain2' else None
        lines = c0['prompt'].split('\n')
        pp = pp or ('\n'.join(lines[:2]) + '\n' + lines[2][:lines[2].rindex(' ')])
        assert TOK.decode(enc(pp).ids) == pp
    out_lines = []
    summ = []
    for name in CKPTS:
        r = run_ckpt(BASE / name, cases, cid)
        s = summarize(name, r['rows'])
        out_lines.append(json.dumps(r, ensure_ascii=False))
        summ.append(s)
        print(json.dumps(s, ensure_ascii=False), flush=True)
    # main anchor gate
    a = next(s for s in summ if s['ckpt'] == 'main')
    assert abs(a['chain2']['acc'] - ANCHOR['main']['chain2']) < 0.005, a['chain2']
    assert abs(a['chain1']['acc'] - ANCHOR['main']['chain1']) < 0.005, a['chain1']
    # verdict (prereg)
    pk = [s for s in summ if s['ckpt'] in ('step25000', 'step65000')]
    pk_probe_r1 = float(np.mean([s['chain2']['probe_rank1_frac'] for s in pk]))
    mn_probe_r1 = a['chain2']['probe_rank1_frac']
    emit_dom = all(
        s['chain2']['fail_split'] and s['chain2']['fail_split']['emission'] >= 2 * max(
            s['chain2']['fail_split']['retrieval'], s['chain2']['fail_split']['select'])
        for s in pk if s['chain2']['fail_split'])
    corr = float(np.corrcoef([s['chain2']['probe_rank1_frac'] for s in summ],
                             [s['chain2']['acc'] for s in summ])[0, 1])
    verdict = 'PROBE-INVALID'
    if corr >= 0.3 and mn_probe_r1 > 0.5:
        if pk_probe_r1 >= 0.9 and emit_dom:
            verdict = 'CHAIN-PEAK-EMISSION-LIMITED'
        elif pk_probe_r1 - mn_probe_r1 >= 0.15:
            verdict = 'CHAIN-PEAK-RETRIEVAL-REAL'
        else:
            verdict = 'MIXED-DECOMPOSITION'
    report = dict(kind='p2d-chainpeak', phase=3821, ckpts=CKPTS,
                  prereg='COLOUR_P2D_PYTHIA_CHAINPEAK_PREREG_v1.md',
                  verdict=verdict, pk_probe_rank1=round(pk_probe_r1, 4),
                  main_probe_rank1=mn_probe_r1, corr_probe_acc=round(corr, 4),
                  summary=summ)
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT / 'scan_results.jsonl').write_text('\n'.join(out_lines) + '\n', encoding='utf-8')
    print('verdict:', verdict, flush=True)
    print('p2d done ->', OUT / 'scan_results.jsonl', flush=True)


if __name__ == '__main__':
    main()
