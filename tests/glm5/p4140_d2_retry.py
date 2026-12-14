"""P4140 D2-retry: fixed-wordface operators, >=64 train transitions/op.

Prereg: tests/glm5/result/p4140_d2_retry/PREREG_v1.md (frozen pre-main).
Design change vs P4136 (frozen): (1) every operator uses ONE fixed wordface
substitution across train+lockbox (POL = clean->dirty); (2) train >=64/op
(NUM 64 sg; POL/TENSE/DISC 64sg+32pl=96). New G-ABS arm: cross-pair transfer
of the fixed-face POL operator -> ABSTRACT vs WORD_FACE_BOUND.
Model: qwen3-14b bf16, row30 primary. GPU serial discipline.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4122_clozesteer as P122  # noqa: F401
from p4136_d2_exam import (NOUN_CANDIDATES, ADJ_PAIRS, PLACES,
                           DISC_PREFIX, PL_IRR, fit_operator, capture, cos)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4140_d2_retry')
LAYERS = 40
ROW_MAIN = 30
SEED = 20261213
N_TRAIN = 64          # sg train nouns per operator (>=64 prereg)
N_PL_TRAIN = 32       # extra pl transitions for POL/TENSE/DISC
N_LOCK = 32           # lockbox nouns (disjoint)
N_ABS_NOUNS = 8       # G-ABS nouns (from lockbox head)
FIX_POL = ('clean', 'dirty')          # fixed wordface pair (prereg)

EXTRA_NOUNS = ['rope', 'bolt', 'wire', 'curtain', 'island', 'cave', 'cliff',
               'almond', 'nut', 'sword', 'shield', 'bottle', 'radio',
               'camera', 'pencil', 'coin', 'ruler', 'bat', 'doll', 'puzzle']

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
    if w.endswith('y') and len(w) > 1 and w[-2] not in 'aeiou':
        out.append(w[:-1] + 'ies')
    return out


def resolve_nouns(tok, n_need=96):
    def ok(word):
        ids = tok.encode(' ' + word, add_special_tokens=False)
        return len(ids) == 1 and tok.decode(ids) == ' ' + word
    keep = []
    for w in NOUN_CANDIDATES + EXTRA_NOUNS:
        if len(keep) >= n_need:
            break
        forms = [p for p in plural_forms(w) if ok(p)]
        if ok(w) and forms:
            keep.append((w, forms[0]))
    assert len(keep) == n_need, f'nouns resolved {len(keep)}/{n_need}'
    return keep


def s_sg(n, plc):
    return f'The {n} was {FIX_POL[0]} near the {plc}.'


def s_sg_pol(n, plc):
    return f'The {n} was {FIX_POL[1]} near the {plc}.'


def s_pl(npl, plc):
    return f'The {npl} were {FIX_POL[0]} near the {plc}.'


def s_pl_pol(npl, plc):
    return f'The {npl} were {FIX_POL[1]} near the {plc}.'


def s_tense(n, plc):
    return f'The {n} will be {FIX_POL[0]} near the {plc}.'


def s_tense_pl(npl, plc):
    return f'The {npl} will be {FIX_POL[0]} near the {plc}.'


def s_disc(n, plc):
    return DISC_PREFIX + f'the {n} was {FIX_POL[0]} near the {plc}.'


def s_disc_pl(npl, plc):
    return DISC_PREFIX + f'the {npl} were {FIX_POL[0]} near the {plc}.'


def build_materials(tok):
    nouns = resolve_nouns(tok)
    tr_n = nouns[:N_TRAIN]
    lk_n = nouns[N_TRAIN:N_TRAIN + N_LOCK]
    place_of = {n: PLACES[i % len(PLACES)] for i, (n, _) in
                enumerate(nouns)}
    mat = {'nouns': nouns, 'place_of': place_of, 'seen': {}, 'lockbox': [],
           'abs_eval': []}
    sg = {k: [] for k in ('base_sg', 'pol_sg', 'num', 'tense_sg', 'disc_sg')}
    pl = {k: [] for k in ('base_pl', 'pol_pl', 'tense_pl', 'disc_pl')}
    for i, (n, npl) in enumerate(tr_n):
        plc = place_of[n]
        sg['base_sg'].append(s_sg(n, plc))
        sg['pol_sg'].append(s_sg_pol(n, plc))
        sg['num'].append(s_pl(npl, plc))
        sg['tense_sg'].append(s_tense(n, plc))
        sg['disc_sg'].append(s_disc(n, plc))
        if i < N_PL_TRAIN:
            pl['base_pl'].append(s_pl(npl, plc))
            pl['pol_pl'].append(s_pl_pol(npl, plc))
            pl['tense_pl'].append(s_tense_pl(npl, plc))
            pl['disc_pl'].append(s_disc_pl(npl, plc))
    mat['seen'] = {'sg': sg, 'pl': pl}
    # lockbox: 4 pair-defs x 8, all sg, fixed wordfaces
    pair_defs = [('POL', 'TENSE'), ('POL', 'NUM'), ('NUM', 'TENSE'),
                 ('DISC', 'POL')]
    for k, (r1, r2) in enumerate(pair_defs):
        for j in range(8):
            n, npl = lk_n[k * 8 + j]
            plc = place_of[n]
            comp = {('POL', 'TENSE'): s_tense_pol(n, plc),
                    ('POL', 'NUM'): s_pl_pol(npl, plc),
                    ('NUM', 'TENSE'): s_pl_tense(npl, plc),
                    ('DISC', 'POL'): DISC_PREFIX
                                    + s_sg_pol(n, plc)[0].lower()
                                    + s_sg_pol(n, plc)[1:]}[(r1, r2)]
            single = {'POL': s_sg_pol(n, plc), 'NUM': s_pl(npl, plc),
                      'TENSE': s_tense(n, plc), 'DISC': s_disc(n, plc)}
            item = {'noun': n, 'noun_pl': npl, 'r1': r1, 'r2': r2,
                    'texts': {'base': s_sg(n, plc),
                              'single_r1': single[r1],
                              'single_r2': single[r2],
                              'composed': comp}}
            mat['lockbox'].append(item)
    # G-ABS eval: 9 other pairs x first 8 lockbox nouns
    for a0, a1 in ADJ_PAIRS[1:]:
        for n, _ in lk_n[:N_ABS_NOUNS]:
            plc = place_of[n]
            mat['abs_eval'].append(
                {'pair': [a0, a1], 'noun': n,
                 'texts': {'a': f'The {n} was {a0} near the {plc}.',
                           'b': f'The {n} was {a1} near the {plc}.'}})
    return mat


def s_tense_pol(n, plc):
    return f'The {n} will be {FIX_POL[1]} near the {plc}.'


def s_pl_tense(npl, plc):
    return f'The {npl} will be {FIX_POL[0]} near the {plc}.'


ALLOWED_MID = set()


def _init_allowed(mat):
    ws = set()
    for n, npl in mat['nouns']:
        ws |= {n, npl}
    ws |= {'was', 'were', 'will', 'be', 'As', 'expected', 'a', 'an',
           'the', 'The'}
    ws |= set(FIX_POL)
    for a0, a1 in ADJ_PAIRS:
        ws |= {a0, a1}
    return ws


def check_frames(tok, mat):
    """Token-diff mid slots must only contain registered words."""
    failures = []
    disc_ids = tok.encode(DISC_PREFIX.strip(), add_special_tokens=False)
    for item in mat['lockbox']:
        b = tok.encode(item['texts']['base'], add_special_tokens=False)
        for key in ('single_r1', 'single_r2', 'composed'):
            t = item['texts'][key]
            c = tok.encode(t, add_special_tokens=False)
            if t.startswith(DISC_PREFIX):
                src = (item['texts']['base'] if key == 'single_r1'
                       and item['r1'] == 'DISC' else
                       item['texts']['single_r2'] if item['r2'] != 'DISC'
                       else item['texts']['single_r1'])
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
            blob = (tok.decode(b[p:len(b) - s]) + ' '
                    + tok.decode(c[p:len(c) - s]))
            blob = blob.replace('.', ' ').replace(',', ' ')
            banned = [w for w in blob.split() if w not in ALLOWED_MID]
            if banned:
                failures.append((item['noun'], key, banned))
    return failures


def run_selftest():
    log('selftest begin (CPU)')
    rng = np.random.RandomState(SEED)
    # trap-1: fixed-wordface regime -- delta = fixed direction scaled by an
    # h-dependent magnitude that IS a function of kernel features (u in
    # span(Xs^T); an intercept-free linear kernel cannot see directions
    # orthogonal to the training row space -- logged as the intrinsic
    # h-dependence boundary of the fitter).
    d = 256
    Xs = rng.standard_normal((96, d)) * 4.0
    base_dir = rng.standard_normal(d)
    base_dir /= np.linalg.norm(base_dir)
    cvec = rng.standard_normal(96)
    u = Xs.T @ cvec
    u /= np.linalg.norm(u)
    Ds = base_dir[None, :] * ((Xs @ u) * 0.1)[:, None]
    op = fit_operator(Xs, Ds)
    h_new = rng.standard_normal(d) * 4.0
    dd = op(h_new) - h_new
    s_true = 0.1 * float(h_new @ u)
    c = cos(dd, s_true * base_dir)
    assert c > 0.95, f'trap-1 fixed-dir recovery cos={c}'
    log(f'trap-1 fixed-dir recovery cos={c:.4f} PASS '
        f'(u in span(Xs^T); constant-offset transfer is a G-O question)')
    # trap-2: rank projection kills out-of-span noise
    _, _, Vt = np.linalg.svd(Ds, full_matrices=False)
    V = Vt[:16].T
    dn = op(h_new) - h_new
    resid = dn - V @ (V.T @ dn)
    assert np.linalg.norm(resid) < 1e-6, 'rank projection leak'
    log('trap-2 rank projection PASS')
    # trap-3: shared-direction pairwise-cos sanity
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
    log(f'G-FRAME smoke PASS ({len(mat["lockbox"])} lockbox items, '
        f'{len(mat["abs_eval"])} abs_eval pairs)')
    texts = (mat['seen']['sg']['base_sg'][:4] + mat['seen']['sg']['num'][:2]
             + [mat['lockbox'][8]['texts'][k]
                for k in ('base', 'single_r1', 'single_r2', 'composed')]
             + [mat['abs_eval'][0]['texts']['a'],
                mat['abs_eval'][0]['texts']['b']])
    st = capture(model, texts, batch=10)
    d_act = st[6, ROW_MAIN] - st[4, ROW_MAIN]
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

    sg, pl = mat['seen']['sg'], mat['seen']['pl']
    texts, idx = [], {}

    def add(key, lst):
        idx[key] = list(range(len(texts), len(texts) + len(lst)))
        texts.extend(lst)

    for k in ('base_sg', 'pol_sg', 'num', 'tense_sg', 'disc_sg'):
        add(k, sg[k])
    for k in ('base_pl', 'pol_pl', 'tense_pl', 'disc_pl'):
        add(k, pl[k])
    lock_idx = []
    for item in mat['lockbox']:
        start = len(texts)
        for k in ('base', 'single_r1', 'single_r2', 'composed'):
            texts.append(item['texts'][k])
        lock_idx.append({'base': start, 'single_r1': start + 1,
                         'single_r2': start + 2, 'composed': start + 3})
    abs_idx = []
    for ev in mat['abs_eval']:
        start = len(texts)
        texts.append(ev['texts']['a'])
        texts.append(ev['texts']['b'])
        abs_idx.append(start)
    log(f'total sentences: {len(texts)} (train {len(idx)} keys + lockbox '
        f'{len(mat["lockbox"])} + abs_eval {len(mat["abs_eval"])})')
    st = capture(model, texts, batch=16)
    log(f'capture done {time.time() - t0:.0f}s')

    # --- fit operators (fixed wordface, >=64 transitions) ---
    R = ROW_MAIN
    ops = {}
    ops['NUM'] = fit_operator(st[idx['base_sg'], R],
                              st[idx['num'], R] - st[idx['base_sg'], R])
    for name, xk, yk in (('POL', 'pol', 'base'), ('TENSE', 'tense', 'base'),
                         ('DISC', 'disc', 'base')):
        ix = idx[f'{xk}_sg'] + idx[f'{xk}_pl']
        iy = idx[f'base_sg'] + idx[f'base_pl']
        ops[name] = fit_operator(st[iy, R], st[ix, R] - st[iy, R])
    log('operators fitted (NUM 64sg; POL/TENSE/DISC 96 mixed sg+pl, '
        'fixed wordfaces)')
    # diagnostic: train delta pairwise cos per operator (prereg: no gate)
    diag_pw = {}
    for name in ('POL', 'TENSE', 'NUM', 'DISC'):
        ds = []
        for name_x, yk, xk in (('POL', 'base_sg', 'pol_sg'),
                               ('TENSE', 'base_sg', 'tense_sg'),
                               ('NUM', 'base_sg', 'num'),
                               ('DISC', 'base_sg', 'disc_sg')):
            if name == name_x:
                ds = [st[b, R] - st[a, R]
                      for a, b in zip(idx[yk], idx[xk])]
                break
        pw = [cos(ds[i], ds[j]) for i in range(len(ds))
              for j in range(i + 1, len(ds))]
        diag_pw[name] = float(np.median(pw))
    log(f'diag train-delta pairwise cos (P4136 mixed-face POL was ~0.112): '
        f'{diag_pw}')

    # --- lockbox evaluation ---
    per_item, dords = [], []
    for item, ix in zip(mat['lockbox'], lock_idx):
        h0 = st[ix['base'], R]
        h1 = st[ix['single_r1'], R]
        h2 = st[ix['single_r2'], R]
        hc = st[ix['composed'], R]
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
            'noun': item['noun'], 'r1': r1, 'r2': r2,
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
        for ids_ in by_pt.values():
            sw = ids_.copy()
            rng.shuffle(sw)
            for a, b in zip(ids_, sw):
                if rng.rand() < 0.5:
                    dd[b] = -dd[a]
        pws = [cos(dd[i], dd[j]) for i in range(len(dd))
               for j in range(i + 1, len(dd))]
        null_meds.append(np.median(pws))
    p_perm = float((np.array(null_meds) >= pw_med).mean())
    gate_d2b = bool(rr >= 0.10 and pw_med >= 0.25 and p_perm < 0.05)

    # --- G-ABS arm ---
    per_abs = []
    for k, ev in enumerate(mat['abs_eval']):
        ha = st[abs_idx[k], R]
        hb = st[abs_idx[k] + 1, R]
        d_pred = ops['POL'](ha) - ha
        d_act = hb - ha
        per_abs.append({'pair': ev['pair'], 'noun': ev['noun'],
                        'cos': cos(d_pred, d_act),
                        'sign': float(d_act @ d_pred)})
    g_abs = float(np.median([p['cos'] for p in per_abs]))
    abs_agree = float((np.array([p['sign'] for p in per_abs]) > 0).mean())
    abstract = bool(g_abs >= 0.30)
    cos_c12 = np.array([p['cos_comp12'] for p in per_item])

    if not gate_go:
        verdict = 'OPERATOR_TRANSFER_FAIL_V2'
    elif gate_d2a:
        verdict = ('D2_PASS_FIXEDFACE_ABSTRACT' if abstract
                   else 'D2_PASS_FIXEDFACE_WORDFACEBOUND')
    else:
        verdict = 'ADDITIVE_FAIL_FIXEDFACE'
    report = {
        'phase': 4140, 'row_main': R, 'seed': SEED,
        'fix_pol_pair': list(FIX_POL),
        'nouns': mat['nouns'], 'place_of': mat['place_of'],
        'diag_train_delta_pw_cos': diag_pw,
        'gate_go': {'per_op_med': g_o, 'pass': gate_go},
        'gate_d2a': {'cos_med': float(np.median(cos_add)),
                     'cos_mean': float(cos_add.mean()),
                     'sign_agree': agree, 'pass': gate_d2a},
        'gate_d2b': {'ratio_med': rr, 'pairwise_cos_med': pw_med,
                     'p_perm': p_perm, 'pass': gate_d2b},
        'gate_abs': {'cos_med': g_abs, 'sign_agree': abs_agree,
                     'abstract': abstract,
                     'per_pair_med': {str(p): float(np.median(
                         [q['cos'] for q in per_abs
                          if tuple(q['pair']) == p]))
                         for p in {tuple(q['pair']) for q in per_abs}}},
        'secondary': {'cos_comp12_med': float(np.median(cos_c12)),
                      'cos_comp12_mean': float(cos_c12.mean())},
        'per_item': per_item, 'per_abs': per_abs,
        'verdict': verdict,
        'elapsed_s': time.time() - t0,
    }
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    np.save(os.path.join(RES, 'dord_vectors.npy'),
            np.stack(dords).astype(np.float32))
    log(f'diag train-delta pw: {diag_pw}')
    log(f'G-O medians: {g_o} pass={gate_go}')
    log(f'G-D2a: cos_med={np.median(cos_add):.4f} agree={agree:.3f} '
        f'pass={gate_d2a}')
    log(f'G-D2b: ratio={rr:.4f} pw_cos={pw_med:.4f} p={p_perm:.3f} '
        f'pass={gate_d2b}')
    log(f'G-ABS: cos_med={g_abs:.4f} agree={abs_agree:.3f} '
        f'abstract={abstract}')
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
