# -*- coding: utf-8 -*-
"""P4025: class-operator steering, same-frame vs cross-frame transfer.

Frames are PREFIXES before the class word (class word stays the
prediction target), so the prediction-position state genuinely varies
across frames. Class ops are LOEO (built from the other 2 entities of
the class). Injection at L34 into the residual stream entering block
34, at the last stem token (which predicts the class word first token).

Prereg: research/glm5/docs/P4025_STEER_PREREG_v1.md
Entities: P4020's 36 new entities (GLM-opened, exploratory).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

OUT = Path('tests/glm5/result/p4025_steer')
MAT20 = Path('tests/glm5/result/p4020_cone_src/materials.json')
N_LAYERS = 40
INJECT_L = 34              # inject into residual stream entering block 34
BATCH = 72
PREFIXES = {'F0': '', 'F1': '其实，', 'F2': '一般来说，',
            'F3': '在通常的分类里，'}
DOSES = (0.5, 1.0, 2.0)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def forward_blocks(model, ids, pos, mask, width, stop):
    nn = ids.shape[0]
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    for b in range(stop):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            xb = pp + layer.mlp.down_proj(hh)
    return xb


def tail_logits(model, ids, pos, mask, width, xb, r1):
    nn = ids.shape[0]
    ang = model.rope(xb, pos)
    for b in range(INJECT_L, N_LAYERS):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            xb = pp + layer.mlp.down_proj(hh)
    return model.logits(xb)[range(nn), r1].float().cpu().numpy()


def batched_ids(model, texts):
    pad = model.tok.pad_token_id
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in texts]
    return build_batch(ids_list, pad, 'cuda')


def stem_logits(model, stems, add_vecs=None, dose=1.0):
    """add_vecs: (B, hidden) numpy or None. Returns (B, vocab) logits at
    r1 = width-2 (last stem token)."""
    out = []
    with model.t.no_grad():
        for st in range(0, len(stems), BATCH):
            chunk = stems[st:st + BATCH]
            vecs = None if add_vecs is None else add_vecs[st:st + BATCH]
            ids, vb, pos, mask, width = batched_ids(model, chunk)
            r1 = width - 2
            assert bool(vb[:, r1].all()), 'r1 not all content'
            xb = forward_blocks(model, ids, pos, mask, width, INJECT_L)
            if vecs is not None:
                nn = ids.shape[0]
                vt = torch.from_numpy(np.ascontiguousarray(
                    np.asarray(vecs, dtype=np.float32))).to(xb.device)
                xb[range(nn), r1] += (dose * vt).to(xb.dtype)
            out.append(tail_logits(model, ids, pos, mask, width, xb,
                                   r1))
            print(f'stem packet {st // BATCH + 1}', flush=True)
    return np.concatenate(out, axis=0)


def sentence_states(model, sentences):
    """L34 states at width-2 for full sentences (ops / norm stats)."""
    out = []
    with model.t.no_grad():
        for st in range(0, len(sentences), BATCH):
            chunk = sentences[st:st + BATCH]
            ids, vb, pos, mask, width = batched_ids(model, chunk)
            r1 = width - 2
            assert bool(vb[:, r1].all())
            xb = forward_blocks(model, ids, pos, mask, width, N_LAYERS)
            nn = ids.shape[0]
            out.append(xb[range(nn), r1].float().cpu().numpy())
            print(f'state packet {st // BATCH + 1}', flush=True)
    return np.concatenate(out, axis=0)


def first_token_ids(tok, words):
    return {w: tok.encode(w, add_special_tokens=False)[0] for w in words}


def sign_test_pos(x):
    x = np.asarray(x, dtype=float)
    x = x[x != 0]                       # ties excluded from effective n
    n = len(x)
    if n == 0:
        return 1.0, 0, 0
    npos = int((x > 0).sum())
    # two-sided exact binomial via normal approx is crude; use exact
    # pmf for n<=72
    from math import comb
    k = max(npos, n - npos)
    p = sum(comb(n, i) for i in range(k, n + 1)) / (2 ** n) * 2
    return min(1.0, p), npos, n


def main(smoke=False):
    t0 = time.time()
    from kv_bf_glm9 import Engine
    m20 = json.loads(MAT20.read_text(encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)
    classes = sorted(set(e2c.values()))
    if smoke:
        # keep whole classes (LOEO needs all 3 mates)
        keep_c = sorted(set(e2c.values()))[:4]
        es = [e for e in es if e2c[e] in keep_c]
    OUT.mkdir(parents=True, exist_ok=True)
    model = Engine()
    tok = model.tok
    ftid = first_token_ids(tok, classes)
    firsts = np.array([ftid[c] for c in classes])

    # ---- 1. LOEO class ops per frame --------------------------------
    ops = {}          # ops[f][e] = LOEO op vector for e's class
    norms = []
    for f, pre in PREFIXES.items():
        D = {}
        sents, keys = [], []
        for e in es:
            sents.append(f'{pre}{e}是一种{e2g[e]}。')
            keys.append(('ISA', e))
            sents.append(f'{pre}{e}是一种{e2c[e]}。')
            keys.append(('BASE', e))
        S = sentence_states(model, sents)
        for i, (kind, e) in enumerate(keys):
            D[(kind, e)] = S[i]
        deltas = {e: D[('ISA', e)] - D[('BASE', e)] for e in es}
        for e in es:
            mates = [x for x in es if e2c[x] == e2c[e] and x != e]
            assert len(mates) == 2
            ops[(f, e)] = (deltas[mates[0]] + deltas[mates[1]]) / 2
        norms.extend(float(np.linalg.norm(deltas[e])) for e in es)
    res = {'op_norm_med': float(np.median(norms))}

    # ---- 2. dose alpha_nat ------------------------------------------
    stems0 = [f'{e}是一种' for e in es]
    lg0 = stem_logits(model, stems0)
    # hidden-state norm at the INJECTION BOUNDARY (entering block 34)
    ids, vb, pos, mask, width = batched_ids(model, stems0[:8])
    with model.t.no_grad():
        xb = forward_blocks(model, ids, pos, mask, width, INJECT_L)
        r1 = width - 2
        nn = ids.shape[0]
        h_norm = float(np.median([float(np.linalg.norm(
            xb[i, r1].float().detach().cpu().numpy()))
            for i in range(nn)]))
    op_med = res['op_norm_med']
    alpha_nat = op_med / max(h_norm, 1e-6)
    res['h_probe_norm'] = h_norm
    res['alpha_nat'] = alpha_nat
    if smoke:
        print('alpha_nat', alpha_nat, 'op_med', op_med,
              'h_norm', h_norm, flush=True)

    # ---- 3. steering arms --------------------------------------------
    # baseline logits per frame
    base_logits = {}
    for f, pre in PREFIXES.items():
        stems = [f'{pre}{e}是一种' for e in es]
        base_logits[f] = stem_logits(model, stems)
    # baseline top-1 rate of true class first token (descriptive G-S0)
    base_true = {f: float(np.mean([
        int(np.argmax(base_logits[f][i]) == ftid[e2c[e]])
        for i, e in enumerate(es)])) for f in PREFIXES}
    res['baseline_true_top1'] = base_true

    rng = np.random.default_rng(4025)
    width_hidden = int(ops[('F0', es[0])].shape[0])   # hidden size
    rand_vecs = {e: (lambda v: v / np.linalg.norm(v) * op_med)(
        rng.standard_normal(width_hidden)) for e in es}

    def delta_true(f, i, lg):
        return float(lg[i, ftid[e2c[es[i]]]] - base_logits[f][i,
                                                             ftid[e2c[es[i]]]])

    arms = {}
    for d in DOSES:
        dose = alpha_nat * d
        # same-frame LOEO op
        for f in PREFIXES:
            mat = np.stack([ops[(f, e)] for e in es])
            lg = stem_logits(model,
                             [f'{PREFIXES[f]}{e}是一种' for e in es],
                             add_vecs=mat, dose=dose)
            arms[f'same_{f}_d{d}'] = [delta_true(f, i, lg)
                                      for i in range(len(es))]
        # cross: F0 op -> other frames
        mat0 = np.stack([ops[('F0', e)] for e in es])
        for f in ('F1', 'F2', 'F3'):
            lg = stem_logits(model,
                             [f'{PREFIXES[f]}{e}是一种' for e in es],
                             add_vecs=mat0, dose=dose)
            arms[f'cross_F0to{f}_d{d}'] = [delta_true(f, i, lg)
                                           for i in range(len(es))]
        # random control
        matr = np.stack([rand_vecs[e] for e in es])
        for f in PREFIXES:
            lg = stem_logits(model,
                             [f'{PREFIXES[f]}{e}是一种' for e in es],
                             add_vecs=matr, dose=dose)
            arms[f'rand_{f}_d{d}'] = [delta_true(f, i, lg)
                                      for i in range(len(es))]
    res['arms'] = arms

    # ---- 4. gates at alpha_nat (d=1.0) -------------------------------
    same0 = arms['same_F0_d1.0']
    rand0 = arms['rand_F0_d1.0']
    p_s1, npos_s1, n_s1 = sign_test_pos(np.array(same0) -
                                        np.array(rand0))
    res['g_S1'] = {
        'same_med': float(np.median(same0)),
        'rand_med': float(np.median(rand0)),
        'sign_p': p_s1, 'n_pos': npos_s1, 'n': n_s1,
        'pass': bool(np.median(same0) > 0 and p_s1 < 0.01)}
    cross_meds = [np.median(arms[f'cross_F0to{f}_d1.0'])
                  for f in ('F1', 'F2', 'F3')]
    ratio = float(np.median(cross_meds) / max(np.median(same0), 1e-9))
    res['g_S2'] = {'cross_meds': [float(m) for m in cross_meds],
                   'same_med': float(np.median(same0)),
                   'ratio': ratio, 'pass': bool(ratio >= 0.5)}
    if res['g_S1']['pass'] and res['g_S2']['pass']:
        verdict = 'INTERV_TRANSFER'
    elif res['g_S1']['pass']:
        verdict = 'INTERV_FRAMEBOUND'
    else:
        verdict = 'STEER_INEFFECTIVE'
    res['verdict'] = verdict

    # ---- 5. specificity (descriptive): wrong-class op ----------------
    wrong = {}
    for i, e in enumerate(es):
        wc = [c for c in classes if c != e2c[e]][0]
        wrong[e] = wc
    wc_first_ent = {}
    for e in es:
        wc = wrong[e]
        if wc not in wc_first_ent:
            wc_first_ent[wc] = [x for x in es if e2c[x] == wc][0]
    matw = np.stack([ops[('F0', wc_first_ent[wrong[e]])]
                     for e in es])
    lgw = stem_logits(model, stems0, add_vecs=matw, dose=alpha_nat)
    spec = []
    for i, e in enumerate(es):
        wtok = ftid[wrong[e]]
        spec.append(float(lgw[i, wtok] - lg0[i, wtok]))
    res['wrong_op_specificity_med'] = float(np.median(spec))

    res['meta'] = {'mode': 'smoke' if smoke else 'main',
                   'n_entities': len(es), 'model': 'GLM4-9B',
                   'inject_layer': INJECT_L,
                   'prereg': 'P4025_STEER_PREREG_v1.md',
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    tag = 'smoke' if smoke else 'main'
    (OUT / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    show = ['op_norm_med', 'alpha_nat', 'baseline_true_top1', 'g_S1',
            'g_S2', 'verdict', 'wrong_op_specificity_med']
    print(json.dumps({k: res.get(k) for k in show}, ensure_ascii=False,
                     indent=1, default=float))
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


def selftest():
    # sign test
    p, npos, n = sign_test_pos(np.ones(36))
    assert npos == 36 and p < 1e-6
    p0, _, _ = sign_test_pos(np.zeros(36))
    assert abs(p0 - 1.0) < 1e-9
    p2, _, _ = sign_test_pos(-np.ones(36))
    assert p2 <= 1.0
    # first token extraction
    m20 = json.loads(MAT20.read_text(encoding='utf-8'))
    assert len({p['e'] for p in m20['pairs']}) == 36
    assert len(set(p['c'] for p in m20['pairs'])) == 12
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/hf/glm4-9b-chat-hf',
                                        local_files_only=True)
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    classes = sorted(set(e2c.values()))
    ftid = {c: tok.encode(c, add_special_tokens=False)[0] for c in
            classes}
    # distinct first tokens for distinct classes (comparison validity)
    assert len(set(ftid.values())) == len(classes), \
        'class words share first token'
    # stems tokenize with content tail
    for e in sorted(e2c):
        ids = tok.encode(f'{e}是一种', add_special_tokens=False)
        assert len(ids) >= 2      # entity (1-2 tok) + 是一种
    # mates structure
    for e in e2c:
        mates = [x for x in e2c if e2c[x] == e2c[e] and x != e]
        assert len(mates) == 2
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
