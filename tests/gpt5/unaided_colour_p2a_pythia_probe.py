# -*- coding: utf-8 -*-
"""P2a v2 pythia-160m feasibility pre-check (CPU, no GPU contention with C19 chain).

v1 lesson: `Answer:` -> next-token scoring is position-misaligned for pythia
(it emits formatting tokens first, color word lands 2nd/3rd). v2 scoring =
greedy decode up to 4 steps, score = first color-word token encountered.
Verified: base 0/32, direct 28/32, chain1 7/32, chain2 3/32 on main snapshot.

Adds per-layer geometry: 11 color embedding-row readout directions (both
' X' and 'X' forms averaged), projection margin (taught - max other) per
hidden state L0-12 on the direct arm. Output feeds the P2b preregistration.
"""
import json
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
BASE = REPO / 'models/hf/pythia-160m'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2a_pythia_probe'
OUT.mkdir(parents=True, exist_ok=True)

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
    n_layers = model.config.num_hidden_layers
    with torch.no_grad():
        W = model.get_input_embeddings().weight.detach()
    cdir = {}
    for c in COLORS:
        v = sorted(cid[c])
        rows = W[v].float()
        rows = rows / (rows.norm(dim=-1, keepdim=True) + 1e-8)
        cdir[c] = rows.mean(0).numpy()
    D = np.stack([cdir[c] for c in COLORS])
    D = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
    res = dict(ckpt=ckpt_dir.name, n_layers=n_layers, arms={}, geom={})
    groups = [c['group'] for c in cases]
    taught_idx = [COLORS.index(c['taught']) for c in cases]
    acc = {g: [0, 0] for g in ('base', 'direct', 'chain1', 'chain2')}
    none_ct = {g: 0 for g in acc}
    wf = []
    prof = {l: [] for l in range(n_layers + 1)}
    for ci, case in enumerate(cases):
        ids = enc(case['prompt']).ids
        g = case['group']
        pred, _ = greedy_color(model, ids, cid)
        acc[g][0] += int(pred == case['taught'])
        acc[g][1] += 1
        if pred is None:
            none_ct[g] += 1
        elif g != 'base' and pred != case['taught']:
            wf.append(pred == 'white')
        if g == 'direct':
            with torch.no_grad():
                hs = model(torch.tensor([ids]), output_hidden_states=True).hidden_states
            ti = taught_idx[ci]
            others = [j for j in range(len(COLORS)) if j != ti]
            for l in range(n_layers + 1):
                pr = D @ hs[l][0, -1].float().numpy()
                prof[l].append(float(pr[ti] - pr[others].max()))
    for g in acc:
        ok, n = acc[g]
        res['arms'][g] = dict(acc=round(ok / max(1, n), 4), n=n, none=none_ct[g])
    res['white_fallback'] = round(float(np.mean(wf)), 4) if wf else None
    res['n_fail_colorword'] = len(wf)
    res['geom'] = {str(l): dict(margin_mean=round(float(np.mean(v)), 4),
                                margin_pos=round(float(np.mean([x > 0 for x in v])), 4))
                   for l, v in prof.items()}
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
    sample_steps = ['main', 'step143000', 'step128000', 'step96000', 'step64000',
                    'step32000', 'step16000', 'step8000', 'step4000', 'step1000', 'step0']
    avail = [s for s in sample_steps if (BASE / s / 'pytorch_model.bin').is_file()]
    out_lines = []
    for s in avail:
        r = run_ckpt(BASE / s, cases, cid)
        out_lines.append(json.dumps(r, ensure_ascii=False))
        print(json.dumps(r, ensure_ascii=False), flush=True)
    report = dict(kind='p2a-feasibility-precheck-v2', cases=len(cases), roundtrip=True,
                  device=DEVICE, n_pairs=N_PAIRS, sampled=len(avail),
                  scoring='greedy-4step-first-colorword')
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT / 'probe_results.jsonl').write_text('\n'.join(out_lines) + '\n', encoding='utf-8')
    print('p2a done ->', OUT / 'probe_results.jsonl', flush=True)


if __name__ == '__main__':
    main()
