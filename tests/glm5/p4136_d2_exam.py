"""P4136 D2 composite-direction exam (T-line gate 2).

Prereg: tests/glm5/result/p4136_d2_exam/PREREG_v1.md
Spec source (frozen): THEORY_COMPOSITION_v1 section 3 row D2 + P4116-Q5.
Operators: O_r(h) = h + P_R(dual-ridge delta), rank 16, lambda 1.0.
Gates: G-FRAME, G-O (operator transfer), G-D2a (additive), G-D2b (order).
Model: qwen3-14b bf16 layer engine. GPU serial discipline.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.getcwd(), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4122_clozesteer as P122  # noqa: F401 (softmax reuse)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4136_d2_exam')
LAYERS = 40
RIDGE_LAM = 1.0
RANK = 16
ROW_MAIN = 30                     # after block 29 (preregistered primary)
BAND = range(26, 35)              # rows 26..34 secondary profile
SEED = 20261213

ADJ_PAIRS = [('clean', 'dirty'), ('safe', 'dangerous'), ('quiet', 'noisy'),
             ('bright', 'dark'), ('smooth', 'rough'), ('sturdy', 'fragile'),
             ('fresh', 'stale'), ('tidy', 'messy'), ('warm', 'cold'),
             ('cheap', 'costly')]
NOUN_CANDIDATES = [
    'dog', 'cat', 'horse', 'lion', 'rabbit', 'wolf', 'bear', 'pig', 'goat',
    'cow', 'duck', 'mouse', 'rat', 'frog', 'panda', 'monkey', 'seal',
    'spider', 'turtle', 'dolphin', 'shark', 'whale', 'apple', 'grape',
    'banana', 'orange', 'berry', 'mango', 'cherry', 'onion', 'carrot',
    'potato', 'tomato', 'pepper', 'bean', 'pea', 'cucumber', 'pumpkin',
    'hammer', 'drill', 'nail', 'screw', 'shovel', 'axe', 'knife', 'spear',
    'bucket', 'barrel', 'crate', 'tray', 'pan', 'pot', 'cup', 'plate',
    'bowl', 'fork', 'jar', 'anchor', 'arrow', 'shield', 'sword', 'cannon',
    'helmet', 'book', 'chair', 'table', 'lamp', 'clock', 'mirror', 'basket',
    'candle', 'pillow', 'blanket', 'guitar', 'drum', 'desk', 'sofa', 'stool',
    'car', 'truck', 'train', 'boat', 'van', 'taxi', 'cart', 'kettle',
    'stove', 'bench', 'cabin', 'bridge', 'valley', 'rose', 'tulip', 'orchid',
]
PL_IRR = {'goose': 'geese', 'mouse': 'mice', 'wolf': 'wolves',
          'knife': 'knives', 'mango': 'mangoes', 'cherry': 'cherries',
          'berry': 'berries', 'potato': 'potatoes', 'tomato': 'tomatoes'}
PLACES = ['garden', 'house', 'river', 'road', 'forest', 'kitchen', 'market',
          'beach', 'farm', 'school']
DISC_PREFIX = 'As expected, '

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def plural_forms(w):
    if w in PL_IRR:
        return [PL_IRR[w]]
    out = [w + 's']
    if w.endswith(('s', 'x', 'ch', 'sh')):
        out.append(w + 'es')
    if w.endswith('y') and w[-2] not in 'aeiou':
        out.append(w[:-1] + 'ies')
    return out


def resolve_nouns(tok, n_need=64):
    """Deterministic vocab gate: keep candidates whose sg and a plural form
    are both single-token with exact decode roundtrip."""
    def ok(word):
        ids = tok.encode(' ' + word, add_special_tokens=False)
        return len(ids) == 1 and tok.decode(ids) == ' ' + word
    keep = []
    for w in NOUN_CANDIDATES:
        if len(keep) >= n_need:
            break
        forms = [p for p in plural_forms(w) if ok(p)]
        if ok(w) and forms:
            keep.append((w, forms[0]))
    assert len(keep) == n_need, f'nouns resolved {len(keep)}/{n_need}'
    return keep


def base_sent(noun, adj, place):
    return f'The {noun} was {adj} near the {place}.'


def pl_sent(npl, adj, place):
    return f'The {npl} were {adj} near the {place}.'


def build_materials(tok):
    nouns = resolve_nouns(tok)                    # [(sg, pl)] x 64
    seen_n = nouns[:32]
    lock_n = nouns[32:]
    adj_of = {n: ADJ_PAIRS[i % len(ADJ_PAIRS)] for i, (n, _) in
              enumerate(nouns)}
    place_of = {n: PLACES[i % len(PLACES)] for i, (n, _) in enumerate(nouns)}
    mat = {'adj_of': dict(adj_of), 'place_of': dict(place_of),
           'nouns': nouns,
           'seen': {k: [] for k in ('base_sg', 'base_pl', 'pol_sg',
                                    'pol_pl', 'tense_sg', 'tense_pl',
                                    'disc_sg', 'disc_pl', 'num')},
           'lockbox': []}
    for i, (n, npl) in enumerate(seen_n):
        a = adj_of[n][0]
        plc = place_of[n]
        mat['seen']['base_sg'].append(base_sent(n, a, plc))
        mat['seen']['pol_sg'].append(base_sent(n, adj_of[n][1], plc))
        mat['seen']['tense_sg'].append(
            f'The {n} will be {a} near the {plc}.')
        mat['seen']['disc_sg'].append(
            DISC_PREFIX + f'the {n} was {a} near the {plc}.')
        mat['seen']['num'].append(pl_sent(npl, a, plc))
        if i < 16:
            mat['seen']['base_pl'].append(pl_sent(npl, a, plc))
            mat['seen']['pol_pl'].append(pl_sent(npl, adj_of[n][1], plc))
            mat['seen']['tense_pl'].append(
                f'The {npl} will be {a} near the {plc}.')
            mat['seen']['disc_pl'].append(
                DISC_PREFIX + f'the {npl} were {a} near the {plc}.')
    pair_defs = [('POL', 'TENSE'), ('POL', 'NUM'), ('NUM', 'TENSE'),
                 ('DISC', 'POL')]
    for k, (r1, r2) in enumerate(pair_defs):
        for j in range(8):
            n, npl = lock_n[k * 8 + j]
            a = adj_of[n][0]
            a2 = adj_of[n][1]
            plc = place_of[n]
            use_pl = (r1, r2) == ('POL', 'TENSE') and j < 4
            item = {'noun': n, 'noun_pl': npl, 'r1': r1, 'r2': r2,
                    'pl': use_pl, 'texts': {}}
            if not use_pl:
                item['texts']['base'] = base_sent(n, a, plc)
                single = {'POL': lambda: base_sent(n, a2, plc),
                          'NUM': lambda: pl_sent(npl, a, plc),
                          'TENSE': lambda: f'The {n} will be {a} '
                                           f'near the {plc}.',
                          'DISC': lambda: DISC_PREFIX + f'the {n} was {a} '
                                           f'near the {plc}.'}
                item['texts']['single_r1'] = single[r1]()
                item['texts']['single_r2'] = single[r2]()
                if (r1, r2) == ('POL', 'NUM'):
                    comp = pl_sent(npl, a2, plc)
                elif (r1, r2) == ('POL', 'TENSE'):
                    comp = f'The {n} will be {a2} near the {plc}.'
                elif (r1, r2) == ('NUM', 'TENSE'):
                    comp = f'The {npl} will be {a} near the {plc}.'
                else:
                    comp = DISC_PREFIX + f'the {n} was {a2} near the {plc}.'
                item['texts']['composed'] = comp
            else:
                item['texts']['base'] = pl_sent(npl, a, plc)
                item['texts']['single_r1'] = pl_sent(npl, a2, plc)
                item['texts']['single_r2'] = (
                    f'The {npl} will be {a} near the {plc}.')
                item['texts']['composed'] = (
                    f'The {npl} will be {a2} near the {plc}.')
            mat['lockbox'].append(item)
    return mat


def check_frames(tok, mat):
    """G-FRAME: token diffs exactly the registered slots (or DISC prefix)."""
    failures = []
    disc_ids = tok.encode(DISC_PREFIX.strip(), add_special_tokens=False)
    for item in mat['lockbox']:
        base = item['texts']['base']
        b = tok.encode(base, add_special_tokens=False)
        for key in ('single_r1', 'single_r2', 'composed'):
            t = item['texts'][key]
            c = tok.encode(t, add_special_tokens=False)
            if t.startswith(DISC_PREFIX):
                # expected rest: DISC-only single -> lowercased base;
                # composed -> lowercased non-DISC slot-edited text
                if key == 'single_r1' and item['r1'] == 'DISC':
                    src = base
                else:
                    src = item['texts']['single_r2'] if item['r2'] != 'DISC' \
                        else item['texts']['single_r1']
                expect = src[0].lower() + src[1:]
                if (c[:len(disc_ids)] != disc_ids
                        or tok.decode(c[len(disc_ids):]).strip() != expect):
                    failures.append((item['noun'], key, 'disc-structure'))
                continue
            p = 0
            while p < min(len(b), len(c)) and b[p] == c[p]:
                p += 1
            s = 0
            while (s < min(len(b), len(c)) - p
                   and b[len(b) - 1 - s] == c[len(c) - 1 - s]):
                s += 1
            mid_b = tok.decode(b[p:len(b) - s])
            mid_c = tok.decode(c[p:len(c) - s])
            blob = (mid_b + ' | ' + mid_c).replace('.', ' ').replace(
                ',', ' ')
            banned = [w for w in blob.split()
                      if w not in ALLOWED_MID and w != '|']
            if banned:
                failures.append((item['noun'], key, banned))
    return failures


ALLOWED_MID = set()


def _init_allowed(mat):
    ws = set()
    for n, npl in mat['nouns']:
        ws |= {n, npl}
    ws |= {'was', 'were', 'will', 'be', 'As', 'expected', 'a', 'an',
           'the', 'The'}
    for a, b in ADJ_PAIRS:
        ws |= {a, b}
    return ws


def fit_operator(Xs, Ds):
    """Dual ridge delta field with rank-16 output projection.
    O(h) = h + V V^T (Kh (K+lam I)^-1 Ds)."""
    K = Xs @ Xs.T
    A = np.linalg.solve(K + RIDGE_LAM * np.eye(len(Xs)), Ds)     # (n,d)
    _, _, Vt = np.linalg.svd(Ds, full_matrices=False)
    V = Vt[:RANK].T                                              # (d,16)

    def op(h):
        kh = Xs @ h
        d_raw = kh @ A
        return h + V @ (V.T @ d_raw)
    return op


def capture(model, texts, batch=16):
    """Full-row capture (n, 41, W) fp32; left-pad per batch via build_batch."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    t = torch
    out = None
    for s in range(0, len(texts), batch):
        chunk = texts[s:s + batch]
        ids_list = [model.tok.encode(x, add_special_tokens=False)
                    for x in chunk]
        ids, vb, pos, mask, width = build_batch(
            ids_list, model.tok.pad_token_id, 'cuda')
        n = len(chunk)
        states = []
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(n, width, -1)
                    ao = layer.self_attn.o_proj(z)
                    pp = xb + ao
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    mo = layer.mlp.down_proj(hh)
                    xb = pp + mo
                states.append(xb.to(t.float32).cpu().numpy())
        st = np.stack(states).transpose(1, 0, 2, 3)   # (n,40,width,W)
        if out is None:
            out = np.zeros((len(texts), LAYERS + 1, st.shape[-1]),
                           dtype=np.float32)
        for i, x in enumerate(ids_list):
            # row 0 = embedding placeholder (unused); row b+1 = after block b
            out[s + i, 1:] = st[i, :, len(x) - 1]
        log(f'capture {s + n}/{len(texts)}')
    return out


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(a @ b / (na * nb))


def run_selftest():
    log('selftest begin (CPU)')
    rng = np.random.RandomState(SEED)
    # trap-1: dual ridge recovers a known low-rank map in the recoverable
    # regime (true-map rowspace inside rowspace(Xs); linear-kernel ridge
    # rowspace is span(Xs) -- this is the regime the exam assumes)
    d = 256
    Xs = rng.standard_normal((40, d)) * 4.0        # ||h||~64 like real states
    C = rng.standard_normal((8, 40))
    A = C @ Xs                                     # (8,d), rows in span(Xs)
    B = rng.standard_normal((d, 8))

    def true_op(h):
        return h + B @ (A @ h)
    Ds = np.stack([true_op(x) - x for x in Xs])
    op = fit_operator(Xs, Ds)
    h_new = rng.standard_normal(d) * 4.0
    c = cos(op(h_new) - h_new, true_op(h_new) - h_new)
    assert c > 0.90, f'ridge recovery cos={c}'
    log(f'trap-1 ridge recovery cos={c:.4f} PASS')
    # trap-2: rank projection kills out-of-span noise
    _, _, Vt = np.linalg.svd(Ds, full_matrices=False)
    V = Vt[:RANK].T
    dn = op(h_new) - h_new
    resid = dn - V @ (V.T @ dn)
    assert np.linalg.norm(resid) < 1e-6, 'rank projection leak'
    log('trap-2 rank projection PASS')
    # trap-3: shared-direction pairwise-cos sanity
    base_dir = rng.standard_normal(d)
    dords = base_dir[None] + rng.standard_normal((10, d)) * 0.01
    pm = [cos(dords[i], dords[j]) for i in range(10)
          for j in range(i + 1, 10)]
    assert np.median(pm) > 0.95, 'trap-3 sanity'
    log('trap-3 pairwise-cos sanity PASS')
    log('selftest ALL PASS')
    return True


def run_smoke():
    from kv_bf_qwen14 import Engine
    model = Engine()
    mat = build_materials(model.tok)
    global ALLOWED_MID
    ALLOWED_MID = _init_allowed(mat)
    fails = check_frames(model.tok, mat)
    assert not fails, f'G-FRAME smoke failures: {fails[:5]}'
    log('G-FRAME smoke PASS (32 lockbox items)')
    texts = (mat['seen']['base_sg'][:4] + mat['seen']['num'][:2]
             + [mat['lockbox'][8]['texts'][k]
                for k in ('base', 'single_r1', 'single_r2', 'composed')])
    st = capture(model, texts, batch=10)
    d_act = st[6, ROW_MAIN] - st[4, ROW_MAIN]    # base -> composed
    assert np.linalg.norm(d_act) > 1e-6
    log(f'smoke |delta(composed)| = {np.linalg.norm(d_act):.3f}')
    log('smoke PASS')
    return True


def run_main():
    from kv_bf_qwen14 import Engine
    t0 = time.time()
    model = Engine()
    mat = build_materials(model.tok)
    global ALLOWED_MID
    ALLOWED_MID = _init_allowed(mat)
    fails = check_frames(model.tok, mat)
    assert not fails, f'G-FRAME main failures: {fails[:5]}'
    log('G-FRAME PASS (32 lockbox items)')

    seen_keys = ('base_sg', 'base_pl', 'pol_sg', 'pol_pl', 'tense_sg',
                 'tense_pl', 'disc_sg', 'disc_pl', 'num')
    seen_texts = []
    seen_idx = {}
    for k in seen_keys:
        seen_idx[k] = list(range(len(seen_texts),
                                 len(seen_texts) + len(mat['seen'][k])))
        seen_texts += mat['seen'][k]
    lock_texts = []
    lock_idx = []
    for item in mat['lockbox']:
        start = len(lock_texts)
        for k in ('base', 'single_r1', 'single_r2', 'composed'):
            lock_texts.append(item['texts'][k])
        lock_idx.append({'base': start, 'single_r1': start + 1,
                         'single_r2': start + 2, 'composed': start + 3})
    all_texts = seen_texts + lock_texts
    log(f'total sentences: {len(all_texts)} '
        f'(seen {len(seen_texts)} + lockbox {len(lock_texts)})')
    st = capture(model, all_texts, batch=16)
    log(f'capture done {time.time() - t0:.0f}s')

    # --- fit operators on seen transitions ---
    base_sg, base_pl = seen_idx['base_sg'], seen_idx['base_pl']
    ops = {}
    Xs = st[base_sg, ROW_MAIN]
    ops['NUM'] = fit_operator(Xs, st[seen_idx['num'], ROW_MAIN] - Xs)
    for name in ('POL', 'TENSE', 'DISC'):
        idx_x = base_sg[:16] + base_pl
        key = name.lower()
        idx_y = seen_idx[f'{key}_sg'][:16] + seen_idx[f'{key}_pl']
        Xs = st[idx_x, ROW_MAIN]
        ops[name] = fit_operator(Xs, st[idx_y, ROW_MAIN] - Xs)
    log('operators fitted (NUM/POL/TENSE/DISC)')

    # --- lockbox evaluation ---
    per_item, dords = [], []
    for item, ix in zip(mat['lockbox'], lock_idx):
        h0 = st[ix['base'], ROW_MAIN]
        h1 = st[ix['single_r1'], ROW_MAIN]
        h2 = st[ix['single_r2'], ROW_MAIN]
        hc = st[ix['composed'], ROW_MAIN]
        d_act = hc - h0
        r1, r2 = item['r1'], item['r2']
        d1 = ops[r1](h0) - h0
        d2 = ops[r2](h0) - h0
        d_add = d1 + d2
        c12 = ops[r2](ops[r1](h0))
        c21 = ops[r1](ops[r2](h0))
        d_ord = c12 - c21
        dords.append(d_ord)
        per_item.append({
            'noun': item['noun'], 'r1': r1, 'r2': r2, 'pl': item['pl'],
            'go1': cos(d1, h1 - h0), 'go2': cos(d2, h2 - h0),
            'cos_add': cos(d_act, d_add),
            'sign_add': float(d_act @ d_add),
            'cos_comp12': cos(d_act, c12 - h0),
            'ord_ratio': float(np.linalg.norm(d_ord)
                               / (np.linalg.norm(d_add) + 1e-9)),
        })
    g_o = {}
    for op_ in ('POL', 'TENSE', 'NUM', 'DISC'):
        vals = [p['go1'] if p['r1'] == op_ else p['go2'] for p in per_item
                if op_ in (p['r1'], p['r2'])]
        g_o[op_] = float(np.median(vals))
    gate_go = all(v >= 0.30 for v in g_o.values())
    cos_add = np.array([p['cos_add'] for p in per_item])
    agree = float((np.array([p['sign_add'] for p in per_item]) > 0).mean())
    gate_d2a = bool(np.median(cos_add) >= 0.30 and agree >= 0.75)
    rr = float(np.median([p['ord_ratio'] for p in per_item]))
    pw = [cos(dords[i], dords[j]) for i in range(len(dords))
          for j in range(i + 1, len(dords))]
    pw_med = float(np.median(pw))
    rng = np.random.RandomState(SEED)
    by_pt = {}
    for k, item in enumerate(mat['lockbox']):
        by_pt.setdefault((item['r1'], item['r2']), []).append(k)
    null_meds = []
    for _ in range(200):
        dd = list(dords)
        for idxs in by_pt.values():
            sw = idxs.copy()
            rng.shuffle(sw)
            for a, b in zip(idxs, sw):
                if rng.rand() < 0.5:
                    dd[b] = -dd[a]
        pws = [cos(dd[i], dd[j]) for i in range(len(dd))
               for j in range(i + 1, len(dd))]
        null_meds.append(np.median(pws))
    p_perm = float((np.array(null_meds) >= pw_med).mean())
    gate_d2b = bool(rr >= 0.10 and pw_med >= 0.25 and p_perm < 0.05)
    order_absent = bool(rr < 0.05)
    cos_c12 = np.array([p['cos_comp12'] for p in per_item])

    if not gate_go:
        verdict = 'OPERATOR_TRANSFER_FAIL'
    elif gate_d2a and gate_d2b:
        verdict = 'D2_PASS'
    elif gate_d2a:
        verdict = 'ADDITIVE_ONLY'
    else:
        verdict = 'D2_FAIL'
    report = {
        'phase': 4136, 'row_main': ROW_MAIN, 'seed': SEED,
        'nouns': mat['nouns'],
        'gate_go': {'per_op_med': g_o, 'pass': gate_go},
        'gate_d2a': {'cos_med': float(np.median(cos_add)),
                     'cos_mean': float(cos_add.mean()),
                     'sign_agree': agree, 'pass': gate_d2a},
        'gate_d2b': {'ratio_med': rr, 'pairwise_cos_med': pw_med,
                     'p_perm': p_perm, 'pass': gate_d2b,
                     'order_absent': order_absent},
        'secondary': {'cos_comp12_med': float(np.median(cos_c12)),
                      'cos_comp12_mean': float(cos_c12.mean())},
        'per_item': per_item,
        'verdict': verdict,
        'elapsed_s': time.time() - t0,
    }
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    np.save(os.path.join(RES, 'dord_vectors.npy'),
            np.stack(dords).astype(np.float32))
    log(f'G-O medians: {g_o} pass={gate_go}')
    log(f'G-D2a: cos_med={np.median(cos_add):.4f} agree={agree:.3f} '
        f'pass={gate_d2a}')
    log(f'G-D2b: ratio={rr:.4f} pw_cos={pw_med:.4f} p={p_perm:.3f} '
        f'pass={gate_d2b}')
    log(f'secondary cos_comp12 med={np.median(cos_c12):.4f}')
    log(f'VERDICT: {verdict}')
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
    with open(os.path.join(RES, f'run_log_{a.stage}.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(log_lines))


if __name__ == '__main__':
    main()
