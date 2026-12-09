# -*- coding: utf-8 -*-
"""P2b pythia-160m crystallization curve full scan (Phase 3819, CPU only).

155 checkpoints (step0..step143000 + main), 128 cases identical to P2a
(seed 2026120818). Scoring: greedy <=4 steps, first color-word token.
Incremental jsonl + resume. No geometry (embedding-row direction already
rejected in P2a / C5 E-12 family).
"""
import json
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
BASE = REPO / 'models/hf/pythia-160m'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2b_pythia_crystal'
OUT.mkdir(parents=True, exist_ok=True)
RES = OUT / 'scan_results.jsonl'

COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()
SEED = 2026120818
N_PAIRS = 32
DEVICE = 'cpu'

from tokenizers import Tokenizer
from transformers import GPTNeoXForCausalLM
import torch

TOK = Tokenizer.from_file(str(BASE / 'main' / 'tokenizer.json'))


def enc(txt):
    return TOK.encode(txt, add_special_tokens=False)


def gen_pseudowords(n, seed=SEED):
    onsets = 'b d f g k l m n p r s t v z br dr gl pl st tr sl fr cl cr fl gr pr sk sm sn sp sw tw bl'.split()
    nuclei = 'a e i o u ai ea oo ou ee ay'.split()
    codas = 'b d f g k l m n p r s t z nk mp nd rk ck ft lt nt ng rt ct th'.split()
    lc = [c.lower() for c in COLORS]
    rng = np.random.default_rng(seed)
    words, seen, rounds = [], set(), 0
    while len(words) < n:
        rounds += 1
        assert rounds < n * 400, 'pseudoword space exhausted'
        w = str(rng.choice(onsets)) + str(rng.choice(nuclei)) + str(rng.choice(codas))
        if w in seen:
            continue
        seen.add(w)
        if any(cl in w for cl in lc):
            continue
        ids = TOK.encode(' ' + w).ids
        ids0 = TOK.encode(w).ids
        if len(ids) != 1 and len(ids0) != 1:
            continue
        if TOK.decode(ids).strip() != w:
            continue
        words.append(w)
    return words


FILL = ('The report lists several ordinary items and describes them in plain everyday language.',
        'A short note about common household objects appears in the appendix of the booklet.')
ASK_PRE = 'Question: What is the most typical color of the'


def build_cases():
    rng = np.random.default_rng(SEED)
    words = gen_pseudowords(N_PAIRS * 3)
    pairs = [(words[2 * i], words[2 * i + 1]) for i in range(N_PAIRS)]
    taught = [int(rng.integers(0, len(COLORS))) for _ in pairs]
    cases = []
    for g in ('base', 'direct', 'chain1', 'chain2'):
        for pi, (A, B) in enumerate(pairs):
            col = COLORS[taught[pi]]
            s_teach = f'The {A} is {col}.'
            s_rel = f'The {B} has the same color as the {A}.'
            s_dir = f'The {B} is {col}.'
            s_fill = FILL[pi % 2]
            if g == 'base':
                sents = []
            elif g == 'direct':
                sents = [s_teach, s_fill, s_dir]
            elif g == 'chain1':
                sents = [s_teach, s_fill, s_rel]
            else:
                sents = [s_teach, s_fill, s_rel, FILL[1 - pi % 2],
                         f'The {words[N_PAIRS * 2 + pi]} has the same color as the {B}.']
            C = words[N_PAIRS * 2 + pi] if g == 'chain2' else B
            prompt = (''.join(s + '\n' for s in sents)
                      + f'{ASK_PRE} {C}? Answer:')
            cases.append(dict(group=g, pair=pi, taught=col, asked=C, prompt=prompt))
    return cases


def greedy_color(model, ids, cid, max_steps=4):
    seq = list(ids)
    for _ in range(max_steps):
        with torch.no_grad():
            lg = model(torch.tensor([seq])).logits[0, -1]
        nxt = int(lg.argmax())
        for c, v in cid.items():
            if nxt in v:
                return c, lg
        seq = seq + [nxt]
    return None, lg


def run_ckpt(ckpt_dir, cases, cid):
    model = GPTNeoXForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.float32).to(DEVICE).eval()
    acc = {g: [0, 0] for g in ('base', 'direct', 'chain1', 'chain2')}
    none_ct = {g: 0 for g in acc}
    wf = []
    for case in cases:
        ids = enc(case['prompt']).ids
        g = case['group']
        pred, _ = greedy_color(model, ids, cid)
        acc[g][0] += int(pred == case['taught'])
        acc[g][1] += 1
        if pred is None:
            none_ct[g] += 1
        elif g != 'base' and pred != case['taught']:
            wf.append(pred == 'white')
    res = dict(ckpt=ckpt_dir.name, arms={})
    for g in acc:
        ok, n = acc[g]
        res['arms'][g] = dict(acc=round(ok / max(1, n), 4), ok=ok, n=n, none=none_ct[g])
    res['white_fallback'] = round(float(np.mean(wf)), 4) if wf else None
    res['n_fail_colorword'] = len(wf)
    del model
    return res


def main():
    cases = build_cases()
    rts = [TOK.decode(enc(c['prompt']).ids) == c['prompt'] for c in cases[:5]]
    assert all(rts), rts
    cid = {}
    for c in COLORS:
        v = set()
        for form in (' ' + c, c):
            e = TOK.encode(form, add_special_tokens=False).ids
            if len(e) == 1:
                v.add(e[0])
        assert v, c
        cid[c] = v
    ckpts = sorted([d for d in BASE.iterdir() if d.is_dir() and (d / 'pytorch_model.bin').is_file()],
                   key=lambda d: (0 if d.name == 'main' else 1, d.name))
    done = set()
    if RES.is_file():
        for line in RES.read_text(encoding='utf-8').splitlines():
            if line.strip():
                done.add(json.loads(line)['ckpt'])
    print(f'p2b: {len(ckpts)} checkpoints, {len(done)} already done', flush=True)
    for d in ckpts:
        if d.name in done:
            continue
        r = run_ckpt(d, cases, cid)
        with RES.open('a', encoding='utf-8') as f:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
        a = r['arms']
        print(f"{d.name}: base={a['base']['acc']} direct={a['direct']['acc']} "
              f"chain1={a['chain1']['acc']} chain2={a['chain2']['acc']} "
              f"none_d={a['direct']['none']}", flush=True)
    report = dict(kind='p2b-crystal-full-scan', phase=3819, cases=len(cases),
                  n_ckpt=len(ckpts), done_before=len(done), device=DEVICE,
                  scoring='greedy-4step-first-colorword', prereg='COLOUR_P2B_PYTHIA_CRYSTAL_PREREG_v1.md')
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print('p2b done ->', RES, flush=True)


if __name__ == '__main__':
    main()
