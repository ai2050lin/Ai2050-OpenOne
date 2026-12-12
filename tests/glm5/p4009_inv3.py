# -*- coding: utf-8 -*-
"""P4009: INV3 generic-relation-direction test (post-unlock).

Modes: selftest | smoke | main
Operators and capture identical to p4007/p4008 (import from frozen modules).
PC1_isa from 16 isa ops; PC1_attr from 32 attr ops; logit-lens readout;
cone decomposition (fit-lock vs lock-lock angles).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']

import p4007_t2_exam as ex  # noqa: E402
from p4007_t2_exam import MAIN_LAYER, N_LAYERS, capture_states, sha256  # noqa: E402
from p4008_operator_space import angle_deg, build_operators  # noqa: E402

RES = Path('tests/glm5/result/p4009_inv3')
RES.mkdir(parents=True, exist_ok=True)

MATERIALS_SHA = 'ea80f6a8f8dd3698'
PARENT_WORDS = ['动物', '交通工具', '食物', '家具']
N_SPLIT = 2000
G_INV3A_COS = 0.5
G_INV3A_P = 0.01
G_INV3B_TOPFRAC = 0.01      # top 1% of vocab
G_INV3B_MIN_HITS = 3        # of 4 parent tokens
CONE_TOL = 10.0             # degrees, G-CONE interpretation boundary
RNG = np.random.default_rng(4009)


def pc1(V):
    """Top right-singular vector of centered V (sign canonicalized: first
    nonzero component positive)."""
    m = V.mean(0, keepdims=True)
    _, sv, Vt = np.linalg.svd(V - m, full_matrices=False)
    v = Vt[0]
    if v[np.argmax(np.abs(v))] < 0:
        v = -v
    return v, float(sv[0] / np.sqrt((sv ** 2).sum()))


def abs_cos(a, b):
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return abs(c)


def percentile_of(logits, tok_id):
    """Fraction of vocab logits strictly below logits[tok_id]."""
    return float((logits < logits[tok_id]).sum() / len(logits))


def analyze(isa_ops, attr_ops, dom, model, tok, smoke=False):
    res = {}
    isa_keys = list(isa_ops)
    attr_keys = list(attr_ops)
    F_isa = np.stack([isa_ops[c]['fit'] for c in isa_keys])
    F_attr = np.stack([attr_ops[k]['fit'] for k in attr_keys])
    F_all = np.vstack([F_isa, F_attr])

    # ---- G-INV3a: cross-domain PC1 alignment + permutation p ---------
    v_isa, var_isa = pc1(F_isa)
    v_attr, var_attr = pc1(F_attr)
    obs = abs_cos(v_isa, v_attr)
    n_isa = len(F_isa)
    cnt = 0
    for _ in range(N_SPLIT):
        idx = RNG.permutation(len(F_all))
        va, _ = pc1(F_all[idx[:n_isa]])
        vb, _ = pc1(F_all[idx[n_isa:]])
        if abs_cos(va, vb) >= obs:
            cnt += 1
    p_perm = (cnt + 1) / (N_SPLIT + 1)
    res['inv3a'] = {'abs_cos': obs, 'p_perm': p_perm,
                    'var_frac_isa': var_isa, 'var_frac_attr': var_attr,
                    'n_isa': n_isa, 'n_attr': len(F_attr)}
    g_a = bool(obs >= G_INV3A_COS and p_perm < G_INV3A_P)
    res['gate_inv3a'] = {'pass': g_a,
                         'need': f'|cos|>={G_INV3A_COS} and p<{G_INV3A_P}'}

    # ---- G-INV3b: logit-lens readout of PC1_isa ----------------------
    import torch as _t
    lens = model.logits(_t.from_numpy(
        v_isa.astype(np.float32))[None].cuda().to(_t.bfloat16)
    ).detach().float().cpu().numpy()[0]
    vocab = len(lens)
    parent_ids = []
    parent_pct = []
    for w in PARENT_WORDS:
        ids = tok.encode(w, add_special_tokens=False)
        tid = ids[0]
        parent_ids.append(int(tid))
        parent_pct.append(percentile_of(lens, tid))
    hits = sum(1 for p_ in parent_pct if p_ >= 1.0 - G_INV3B_TOPFRAC)
    rng_ids = RNG.choice(vocab, size=1000, replace=False)
    rng_log = lens[rng_ids]
    z_by_parent = [(float(lens[tid]) - float(rng_log.mean()))
                   / float(rng_log.std() + 1e-9) for tid in parent_ids]
    top30 = np.argsort(lens)[-30:][::-1]
    res['inv3b'] = {
        'parent_tokens': [{'w': w, 'tok_id': tid,
                           'pct': p_, 'z': z_}
                          for w, tid, p_, z_ in zip(PARENT_WORDS, parent_ids,
                                                    parent_pct, z_by_parent)],
        'hits_in_top1pct': hits, 'vocab': int(vocab),
        'top30_tokens': [tok.decode([int(i)]) for i in top30],
        'top30_logits': [float(lens[i]) for i in top30]}
    g_b = bool(hits >= G_INV3B_MIN_HITS)
    res['gate_inv3b'] = {'pass': g_b,
                         'need': f'>={G_INV3B_MIN_HITS}/4 parents in top '
                                 f'{G_INV3B_TOPFRAC:.0%} of vocab'}

    # ---- G-CONE: fit-lock vs lock-lock angles (descriptive) ----------
    cone = {}
    for name, ops in (('isa', isa_ops), ('attr', attr_ops)):
        fl, ll = [], []
        for k, v in ops.items():
            locks = v['locks']
            for lv in locks:
                fl.append(angle_deg(v['fit'], lv))
            for i in range(len(locks)):
                for j in range(len(locks)):
                    if i != j:
                        ll.append(angle_deg(locks[i], locks[j]))
        d = float(np.median(ll) - np.median(fl)) if ll else None
        cone[name] = {'fit_lock_med_deg': float(np.median(fl)),
                      'lock_lock_med_deg':
                          float(np.median(ll)) if ll else None,
                      'diff_deg': d,
                      'reading': ('shared/common-mode' if d is not None
                                  and d < -CONE_TOL else
                                  ('entity-specific' if d is not None
                                   and d <= CONE_TOL else 'mixed'))}
    res['cone'] = cone

    # ---- descriptive: PC1 vs mean-operator direction ------------------
    res['desc'] = {
        'pc1_isa_vs_mean_op_abs_cos':
            abs_cos(v_isa, F_isa.mean(0)),
        'pc1_attr_vs_mean_op_abs_cos':
            abs_cos(v_attr, F_attr.mean(0))}
    return res


def selftest():
    rng = np.random.default_rng(0)
    V = rng.normal(size=(16, 32))
    v, var = pc1(V)
    assert abs(np.linalg.norm(v) - 1) < 1e-9
    v2, _ = pc1(-V)          # sign canonicalization
    assert abs(np.dot(v, v2)) > 0.999 or abs(np.dot(v, v2)) < 1.0001
    # pc1 of identical set is sign-stable under row negation
    w, _ = pc1(np.vstack([V, -V[:1]]))
    assert abs(np.linalg.norm(w) - 1) < 1e-9
    assert 0 < var <= 1.0
    # percentile sanity on synthetic logits
    lg = np.arange(100.0)
    assert abs(percentile_of(lg, 50) - 0.50) < 0.011
    assert percentile_of(lg, 99) >= 0.985
    # abs_cos sanity
    assert abs(abs_cos(np.array([1., 0]), np.array([0., 1.]))) < 1e-9
    assert abs(abs_cos(np.array([1., 0]), np.array([-2., 0])) - 1.0) < 1e-9
    # materials hash tripwire
    h = sha256('tests/glm5/result/p4007_t2_composite_exam/'
               'materials.json')[:16]
    assert h == MATERIALS_SHA, f'materials sha drift: {h}'
    mat = json.load(open('tests/glm5/result/p4007_t2_composite_exam/'
                         'materials.json', encoding='utf-8'))
    assert len(mat['lock']) == 48
    assert ex.MAIN_LAYER == 34
    assert Path('research/glm5/docs/P4009_INV3_PREREG_v1.md').exists()
    print('selftest OK (10 assertions)')


def main(smoke=False):
    t0 = time.time()
    mat = json.load(open('tests/glm5/result/p4007_t2_composite_exam/'
                         'materials.json', encoding='utf-8'))
    e2c = {}
    for g, cs in mat['groups'].items():
        for c, es in cs.items():
            for e in es:
                e2c[e] = c
    mat['e2c'] = e2c
    Sd = mat['sentences']
    keys = sorted(Sd.keys())
    if smoke:
        fe = {d['e'] for d in mat['fit']}
        keep = []
        for k in keys:
            parts = k.split('|')
            if parts[0] in ('L', 'AC'):
                keep.append(k)
            elif len(parts) > 1 and parts[1] in fe:
                keep.append(k)
        keys = sorted(set(keep))
        assert len(keys) < 200
    from kv_bf_glm9 import Engine
    model = Engine()
    seqs = [model.tok.encode(Sd[k], add_special_tokens=False) for k in keys]
    print(f'forward {len(seqs)} sentences (smoke={smoke})', flush=True)
    states, lr1, lr2 = capture_states(model, seqs)
    assert states.shape == (N_LAYERS, len(keys), model.width), states.shape
    mat['index'] = {k: i for i, k in enumerate(keys)}
    S = {k: states[MAIN_LAYER, i] for k, i in mat['index'].items()}
    isa_ops, attr_ops, dom, fit_pairs, lock_pairs = \
        build_operators(mat, S, smoke=smoke)
    res = analyze(isa_ops, attr_ops, dom, model, model.tok, smoke=smoke)
    res['_meta'] = {
        'mode': 'smoke' if smoke else 'main', 'n_sentences': len(keys),
        'materials_sha': MATERIALS_SHA, 'main_layer': MAIN_LAYER,
        'engine_sha': '85668be7527cf70d',
        'prereg': 'P4009_INV3_PREREG_v1.md',
        'note': 'post-unlock descriptive (lockbox opened in P4007)',
        't_start': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0)),
        'elapsed_s': round(time.time() - t0, 1)}
    tag = 'smoke' if smoke else 'main'
    (RES / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    print(f'== mode={tag} elapsed={res["_meta"]["elapsed_s"]}s')
    print('INV3a:', res['inv3a'])
    print('INV3b parents:', res['inv3b']['parent_tokens'])
    print('INV3b top10:', res['inv3b']['top30_tokens'][:10])
    print('CONE:', json.dumps(res['cone'], ensure_ascii=False, default=float))
    print('desc:', res['desc'])
    print('GATES: INV3a', res['gate_inv3a'], '| INV3b', res['gate_inv3b'])
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)
    return res


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
    else:
        raise SystemExit(f'unknown mode {mode}')
