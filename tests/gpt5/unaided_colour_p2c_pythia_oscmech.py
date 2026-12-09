# -*- coding: utf-8 -*-
"""P2c pythia oscillation-band mechanism discrimination (Phase 3820, CPU).

Valley vs peak checkpoints, chain1 (true KV dereference) primary arms:
  chain1-std   : P2b chain1 prompt (replication anchor, must match P2b bitwise)
  chain1-cont  : continuation format `The A is col.\\nfiller\\nThe B is` (format swapped only)
  direct-std   : P2b direct prompt (explicit-copy control)
  teach-effect : logit margin(taught) with-teach minus without-teach at answer position

Verdict branches: VALLEY-FORMAT-DRIFT / VALLEY-PATH-BROKEN / MIXED (prereg).
Materials imported from P2b module (bitwise identical, R-MET-55).
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2c_pythia_oscmech'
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

CKPTS = ['main', 'step96000', 'step101000', 'step103000', 'step104000', 'step106000']

# P2b chain1-std / direct-std acc for anchor check
P2B_ANCHOR = {'main': dict(chain1=0.2188, direct=0.875)}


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


def color_id_lookup(lg, cid):
    """max over all color id variants -> (color, value)"""
    best_c, best_v = None, -1e30
    for c, v in cid.items():
        m = max(float(lg[i]) for i in v)
        if m > best_v:
            best_c, best_v = c, m
    return best_c, best_v


def margin(lg, taught, cid):
    """margin(taught) = max id logit of taught - max over other colors"""
    best_other = -1e30
    for c, v in cid.items():
        if c == taught:
            continue
        m = max(float(lg[i]) for i in v)
        best_other = max(best_other, m)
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


def run_ckpt(ckpt_dir, cases, cid):
    model = GPTNeoXForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.float32).to(DEVICE).eval()
    res = dict(ckpt=ckpt_dir.name, chain1_std=[0, 0], chain1_cont=[0, 0], direct_std=[0, 0],
               none=dict(chain1_std=0, chain1_cont=0, direct_std=0), te=[])
    for case in cases:
        g = case['group']
        if g not in ('chain1', 'direct'):
            continue
        A = None
        # recover A from the rel/dir sentence? simplest: parse from prompt lines
        lines = case['prompt'].split('\n')
        if g == 'chain1':
            teach_line = lines[0]          # The A is col.
            filler = lines[1]
            A = teach_line.split()[1]
            B = case['asked']
            col = case['taught']
            p_std = case['prompt']
            p_cont = f'The {A} is {col}.\n{filler}\nThe {B} is'
            # teach-effect: with vs without teach line at std answer position
            p_wo = '\n'.join(lines[1:])    # filler + question, no teach
        else:
            continue_run_direct = True
        if g == 'chain1':
            pred = greedy_first_color(model, enc(p_std).ids, cid)
            res['chain1_std'][0] += int(pred == col)
            res['chain1_std'][1] += 1
            if pred is None:
                res['none']['chain1_std'] += 1
            pred = greedy_first_color(model, enc(p_cont).ids, cid)
            res['chain1_cont'][0] += int(pred == col)
            res['chain1_cont'][1] += 1
            if pred is None:
                res['none']['chain1_cont'] += 1
            with torch.no_grad():
                lg_w = model(torch.tensor([enc(p_std).ids])).logits[0, -1]
                lg_wo = model(torch.tensor([enc(p_wo).ids])).logits[0, -1]
            res['te'].append(float(margin(lg_w, col, cid) - margin(lg_wo, col, cid)))
        else:
            pred = greedy_first_color(model, enc(case['prompt']).ids, cid)
            res['direct_std'][0] += int(pred == case['taught'])
            res['direct_std'][1] += 1
            if pred is None:
                res['none']['direct_std'] += 1
    out = dict(ckpt=ckpt_dir.name)
    for k in ('chain1_std', 'chain1_cont', 'direct_std'):
        ok, n = res[k]
        out[k] = dict(acc=round(ok / max(1, n), 4), ok=ok, n=n)
    out['none'] = res['none']
    te = np.array(res['te'])
    out['teach_effect'] = dict(median=round(float(np.median(te)), 4),
                               mean=round(float(np.mean(te)), 4),
                               pos_frac=round(float(np.mean(te > 0)), 4), n=len(te))
    del model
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
    report = dict(kind='p2c-oscmech', phase=3820, ckpts=CKPTS,
                  prereg='COLOUR_P2C_PYTHIA_OSCMECH_PREREG_v1.md',
                  scoring='greedy-4step-first-colorword; te=margin(with-teach)-margin(without)',
                  primary='chain1 (true KV dereference; direct answer is explicit in prompt)')
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT / 'scan_results.jsonl').write_text('\n'.join(out_lines) + '\n', encoding='utf-8')
    print('p2c done ->', OUT / 'scan_results.jsonl', flush=True)


if __name__ == '__main__':
    main()
