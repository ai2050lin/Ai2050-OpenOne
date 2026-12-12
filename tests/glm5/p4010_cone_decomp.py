# -*- coding: utf-8 -*-
"""P4010: cone-source variance decomposition (post-unlock descriptive).

Modes: selftest | smoke | main
attr domain: 128 entity-level deltas (16 classes x 2 words x 4 entities).
Nested decomposition: class -> word -> entity; angle stats SA/SB/SD;
cross-domain cone comparison with is-a.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']

import p4007_t2_exam as ex  # noqa: E402
from p4007_t2_exam import MAIN_LAYER, N_LAYERS, capture_states, sha256  # noqa: E402
from p4008_operator_space import angle_deg  # noqa: E402

RES = Path('tests/glm5/result/p4010_cone_decomp')
RES.mkdir(parents=True, exist_ok=True)

MATERIALS_SHA = 'ea80f6a8f8dd3698'
R_WORD_DOM = 1.5
R_ENT_DOM = 2.0 / 3.0
CONE_TOL = 10.0


def med_angle(pairs):
    return float(np.median([angle_deg(a, b) for a, b in pairs]))


def nested_variance(D, cls, word, ent):
    """Nested explained-variance shares: class -> word -> entity.

    At each layer, subtract group means of the current residual and
    account for the explained sum of squares."""

    def expand(R, keys):
        m = {}
        for i, k in enumerate(keys):
            m.setdefault(k, []).append(i)
        return {k: R[idx].mean(0) for k, idx in m.items()}, \
            {k: np.array(idx) for k, idx in m.items()}

    out = {}
    total = float((np.linalg.norm(D, axis=1) ** 2).sum())
    R = D.copy()
    prev = total
    for name, keys in (('class', cls), ('word', word), ('entity', ent)):
        means, idxmap = expand(R, keys)   # means of CURRENT residual
        new_ss = 0.0
        for k, idx in idxmap.items():
            new_ss += float((np.linalg.norm(R[idx] - means[k],
                                            axis=1) ** 2).sum())
        # explained at this layer = (prev residual SS - new residual SS),
        # reported as share of TOTAL SS (orthogonal decomposition)
        out[name] = (prev - new_ss) / total
        for k, idx in idxmap.items():
            R[idx] = R[idx] - means[k]
        prev = float((np.linalg.norm(R, axis=1) ** 2).sum())
    out['residual'] = prev / total
    return out


def analyze(mat, S, smoke=False):
    res = {}
    dk = 'D|' if smoke else 'DL|'
    ak = 'A|' if smoke else 'AL|'

    # ---- attr deltas: 16 classes x 2 words x 4 entities ---------------
    attr_pairs_used = ([a for a in mat['attr_pairs'] if a['fit']]
                       if smoke else mat['attr_pairs'])
    attr_deltas = []
    cls_k, word_k, ent_k, fit_flag = [], [], [], []
    for a in attr_pairs_used:
        c, p, e = a['c'], a['p'], a['e']
        kpre = 'A|' if (smoke or a['fit']) else 'AL|'
        v = S[f'{kpre}{e}|{p}'] - S[f'E|{e}|{c}']
        attr_deltas.append(v)
        cls_k.append(c)
        word_k.append((c, p))
        ent_k.append((c, p, e))
        fit_flag.append(bool(a['fit']))
    D = np.stack(attr_deltas)
    res['n_attr_deltas'] = len(D)

    # A1 angle stats
    SA, SB, SD, SA_fit, SA_lock = [], [], [], [], []
    by_cp = {}
    by_ent = {}
    for i in range(len(D)):
        by_cp.setdefault(word_k[i], []).append(i)
        by_ent.setdefault((ent_k[i][2], ent_k[i][0]), []).append(i)
    for k, idx in by_cp.items():
        for a_ in range(len(idx)):
            for b_ in range(len(idx)):
                if a_ < b_:
                    pr = (D[idx[a_]], D[idx[b_]])
                    SA.append(pr)
                    (SA_fit if fit_flag[idx[a_]] and fit_flag[idx[b_]]
                     else SA_lock if not fit_flag[idx[a_]]
                     and not fit_flag[idx[b_]] else SA).append(pr)
    for k, idx in by_ent.items():
        if len(idx) == 2:
            SB.append((D[idx[0]], D[idx[1]]))
    for i in range(len(D)):
        for j in range(len(D)):
            if i < j and cls_k[i] == cls_k[j] and word_k[i] != word_k[j] \
                    and ent_k[i][2] != ent_k[j][2]:
                SD.append((D[i], D[j]))
    res['a1'] = {
        'SA_within_cp_med_deg': med_angle(SA),
        'SA_fit_med_deg': med_angle(SA_fit) if SA_fit else None,
        'SA_lock_med_deg': med_angle(SA_lock) if SA_lock else None,
        'SB_within_entity_med_deg': med_angle(SB),
        'SD_cross_word_cross_entity_med_deg': med_angle(SD),
        'n_SA': len(SA), 'n_SB': len(SB), 'n_SD': len(SD)}

    # A2 nested variance shares
    cls_arr = np.array(cls_k)
    word_arr = np.array([f'{c}|{p}' for c, p in word_k])
    ent_arr = np.array(ent_k, dtype=object)
    # hierarchy: class -> word -> (class,word,entity); keys must be nested
    cls_keys = [f'C|{v}' for v in cls_k]
    word_keys = [f'W|{c}|{p}' for c, p in word_k]
    ent_keys = [f'E|{c}|{p}|{e}' for c, p, e in ent_k]
    shares = nested_variance(D, cls_keys, word_keys, ent_keys)
    res['a2_variance_shares'] = shares
    W = shares['word']
    Ee = shares['entity']
    R = W / max(Ee, 1e-12)
    verdict_v1 = ('WORD_DOMINANT' if R >= R_WORD_DOM else
                  'ENTITY_DOMINANT' if R <= R_ENT_DOM else 'MIXED')
    res['gv1'] = {'word_share': W, 'entity_share': Ee, 'ratio': R,
                  'verdict': verdict_v1}

    # G-V2: cross-domain cone comparison
    isa_deltas = []
    for d in mat['fit']:
        isa_deltas.append(S[f'D|{d["e"]}|{d["g"]}']
                          - S[f'E|{d["e"]}|{d["c"]}'])
    for d in (mat['fit'] if smoke else mat['lock']):
        isa_deltas.append(S[f'{dk}{d["e"]}|{d["g"]}']
                          - S[f'E|{d["e"]}|{d["c"]}'])
    Isa = np.stack(isa_deltas)
    isa_c = [d['c'] for d in mat['fit']] + \
        [d['c'] for d in (mat['fit'] if smoke else mat['lock'])]
    isa_cp = [f'{d["c"]}|ISA' for d in mat['fit']] + \
        [f'{d["c"]}|ISA' for d in (mat['fit'] if smoke else mat['lock'])]
    isa_ent = [f'{d["c"]}|{d["e"]}' for d in mat['fit']] + \
        [f'{d["c"]}|{d["e"]}' for d in
         (mat['fit'] if smoke else mat['lock'])]
    isa_pairs = []
    for i in range(len(Isa)):
        for j in range(len(Isa)):
            if i < j and isa_cp[i] == isa_cp[j]:
                isa_pairs.append((Isa[i], Isa[j]))
    sa_isa = med_angle(isa_pairs)
    diff_v2 = abs(res['a1']['SA_within_cp_med_deg'] - sa_isa)
    res['gv2'] = {'isa_SA_med_deg': sa_isa,
                  'attr_SA_med_deg': res['a1']['SA_within_cp_med_deg'],
                  'diff_deg': float(diff_v2),
                  'pass': bool(diff_v2 <= CONE_TOL)}

    # G-V3: fit/lock homogeneity
    if SA_fit and SA_lock:
        d3 = abs(med_angle(SA_lock) - med_angle(SA_fit))
        res['gv3'] = {'fit_med_deg': med_angle(SA_fit),
                      'lock_med_deg': med_angle(SA_lock),
                      'diff_deg': float(d3), 'pass': bool(d3 <= CONE_TOL)}
    else:
        res['gv3'] = {'pass': None, 'note': 'no pure fit/lock pairs'}

    # descriptive: class-level share & top class means norm
    res['desc_class_means_norm'] = {
        c: float(np.linalg.norm(D[[i for i, k in enumerate(cls_k)
                                   if k == c]].mean(0)))
        for c in sorted(set(cls_k))}
    return res


def selftest():
    rng = np.random.default_rng(0)
    # nested variance: perfect class separation -> class share ~1
    base = np.eye(4) * 10.0
    D = np.vstack([base[k] + 0.01 * rng.normal(size=(4, 4))
                   for k in range(4)])
    cls = [f'C|{i}' for i in range(16)]
    word = [f'W|{i}|{j}' for i in range(4) for j in range(4)]
    ent = [f'E|{i}|{j}|{e}' for i in range(4) for j in range(4)
           for e in range(4)]
    D2 = np.vstack([base[i] + 0.01 * rng.normal(size=(4, 4))
                    for i in range(4)])  # 16 rows
    cls2 = [f'C|{i//4}' for i in range(16)]
    word2 = [f'W|{i//4}|{i%4}' for i in range(16)]
    ent2 = [f'E|{i//4}|{i%4}|0' for i in range(16)]
    sh = nested_variance(D2, cls2, word2, ent2)
    assert sh['class'] > 0.99, sh
    # all shares non-negative (projection SS is monotone non-increasing)
    assert all(v >= -1e-9 for v in sh.values()), sh
    # word-dominant synthetic: 2 classes x 4 words x 1 entity,
    # class offsets large, word offsets large within class
    rng2 = np.random.default_rng(7)
    cls_off = [np.array([10., 0, 0, 0]), np.array([0., 10, 0, 0])]
    word_off = [np.array([0., 8, 0, 0]), np.array([0., -8, 0, 0]),
                np.array([0., 0, 8, 0]), np.array([0., 0, -8, 0])]
    rows, c3, w3, e3 = [], [], [], []
    for c in range(2):
        for w in range(4):
            rows.append(cls_off[c] + word_off[w]
                        + 0.05 * rng2.normal(size=4))
            c3.append(f'C|{c}')
            w3.append(f'W|{c}|{w}')
            e3.append(f'E|{c}|{w}')
    D3 = np.stack(rows)
    sh3 = nested_variance(D3, c3, w3, e3)
    # orthogonal decomposition: |cls_off|^2=100, |word_off|^2=64,
    # |noise|^2~0.01 -> class~0.61, word~0.39, entity~0
    assert abs(sh3['class'] - 100.0 / 164.0) < 0.02, sh3
    assert abs(sh3['word'] - 64.0 / 164.0) < 0.02, sh3
    assert sh3['entity'] < 1e-6 and sh3['residual'] < 1e-3, sh3
    assert all(v >= -1e-9 for v in sh3.values()), sh3
    # angle sanity
    assert abs(angle_deg(np.array([1., 0]), np.array([0., 1.])) - 90) < 1e-3
    # hash tripwire
    h = sha256('tests/glm5/result/p4007_t2_composite_exam/'
               'materials.json')[:16]
    assert h == MATERIALS_SHA, f'materials sha drift: {h}'
    mat = json.load(open('tests/glm5/result/p4007_t2_composite_exam/'
                         'materials.json', encoding='utf-8'))
    assert sum(1 for a in mat['attr_pairs'] if a['fit']) == 32
    assert len(mat['attr_pairs']) == 128
    assert ex.MAIN_LAYER == 34
    assert Path('research/glm5/docs/P4010_CONE_DECOMP_PREREG_v1.md').exists()
    print('selftest OK (8 assertions)')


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
    res = analyze(mat, S, smoke=smoke)
    res['_meta'] = {
        'mode': 'smoke' if smoke else 'main', 'n_sentences': len(keys),
        'materials_sha': MATERIALS_SHA, 'main_layer': MAIN_LAYER,
        'engine_sha': '85668be7527cf70d',
        'prereg': 'P4010_CONE_DECOMP_PREREG_v1.md',
        'note': 'post-unlock descriptive (lockbox opened in P4007)',
        't_start': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0)),
        'elapsed_s': round(time.time() - t0, 1)}
    tag = 'smoke' if smoke else 'main'
    (RES / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    print(f'== mode={tag} elapsed={res["_meta"]["elapsed_s"]}s')
    print('A1:', json.dumps(res['a1'], default=float))
    print('A2 shares:', res['a2_variance_shares'])
    print('G-V1:', res['gv1'])
    print('G-V2:', res['gv2'])
    print('G-V3:', res['gv3'])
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
