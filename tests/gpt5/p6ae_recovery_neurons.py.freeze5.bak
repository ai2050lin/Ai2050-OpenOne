# -*- coding: utf-8 -*-
"""P6ae (3940): anatomy of recovery-side positive-contribution neurons
(P6x KO-pos drop −0.033). Shared vs class-specific recovery sets;
causal per-class KO. Prereg P6AE_RECOVERY_NEURONS_PREREG_v1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
import p6h_seed_replication as p6hB                              # noqa: E402

OUT = Path('tests/gpt5/result/p6ae_recovery_neurons')
ATTR_BLOCKS = p6x.ATTR_BLOCKS                 # (4..12)
JUDGE_WIN = ATTR_BLOCKS
K_NEURON = 256
RAND_SEEDS = (39401, 39402, 39403)
N_RAND_PAIRS = 20
SHARE_HI = 3.0
SHARE_LO = 1.5
CLS_GATE = 0.01
REPL_GATE = 0.02
VOCABS = (('A', p6cA), ('B', p6hB))


def jaccard(a, b):
    s1, s2 = set(a), set(b)
    return len(s1 & s2) / max(len(s1 | s2), 1)


def class_contrib(model, mat, blocks):
    """Per-class and global neuron contributions from ONE global forward:
    per-row C_{i,j}=HH[i,j]*(D_i @ W_down)[j] with D_i = v̂_c − x_i
    (P6x contrib formula, single GEMM -> class means exactly consistent)."""
    esp0 = [list(range(len(model.tok.encode(p, add_special_tokens=False))))
            for p in mat['iso']]
    caps_iso, _ = p6x.forward_cap(model, mat['iso'], esp0,
                                  mat['ilabels'], list(blocks),
                                  need_full=False)
    cent = {b: p6x.cent_simple(caps_iso[(b, 'AM')], mat['ilabels'])
            for b in blocks}
    cls_idx = {c: i for i, c in enumerate(sorted(set(mat['ilabels'])))}
    caps_full, _ = p6x.forward_cap(
        model, mat['prompts'], mat['spans'], mat['labels'], list(blocks),
        need_full=True)
    contrib_g, contrib_c = {}, {c: {} for c in sorted(set(mat['labels']))}
    labels = mat['labels']
    for b in blocks:
        with model.block(b) as layer:
            W = layer.mlp.down_proj.weight.detach().float().cpu().numpy()
        V = caps_full[(b, 'AM')].astype(np.float64)
        HH = caps_full[(b, 'HH')].astype(np.float64)
        Vc = np.stack([cent[b][cls_idx[labels[i]]]
                       for i in range(len(labels))]).astype(np.float64)
        D = Vc - V
        D /= (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
        G = D @ W.astype(np.float64)
        Crow = HH * G                        # (n, H)
        contrib_g[b] = Crow.mean(0)
        for c in contrib_c:
            rows = [i for i, l in enumerate(labels) if l == c]
            contrib_c[c][b] = Crow[rows].mean(0)
    return contrib_g, contrib_c, cls_idx


def ko_r(model, mat, km):
    caps, _ = p6x.forward_cap(model, mat['prompts'], mat['spans'],
                              mat['labels'], list(JUDGE_WIN),
                              ko_map=km, need_full=False)
    return {b: p6x.r_of(caps[(b, 'AM')], mat['labels']) for b in JUDGE_WIN}


def drop_mean(r_nat, r_arm, win=JUDGE_WIN):
    return float(-np.mean([r_arm[b] - r_nat[b] for b in win]))


def verdict_v1(J, J0):
    r = J / max(J0, 1e-9)
    if r >= SHARE_HI:
        return 'SHARED-RECOVERY-SET', round(r, 2)
    if r <= SHARE_LO:
        return 'CLASS-RECOVERY-SETS', round(r, 2)
    return 'PARTIAL-SHARED', round(r, 2)


def verdict_v2(drops):
    adv = drops['cls'] - drops['glob']
    return ('CLASS-SCAUSED' if adv > CLS_GATE else 'GLOBALLY-CAUSED',
            round(adv, 4))


def verdict_v3(drops):
    if abs(drops['neg'] - drops['rand']) < REPL_GATE:
        return 'REPLICATED'
    return 'NOT-REPLICATED'


def main(smoke=False):
    K = 64 if smoke else K_NEURON
    OUT.mkdir(parents=True, exist_ok=True)
    model = Engine()
    res = {}
    try:
        for tag, mod in VOCABS if not smoke else VOCABS[:1]:
            mat = p6x.true_material(mod, model, smoke)
            contrib_g, contrib_c, cls_idx = class_contrib(
                model, mat, ATTR_BLOCKS)
            H = len(contrib_g[ATTR_BLOCKS[0]])
            # consistency: balanced class mean == global (exact by
            # construction — single per-row contribution matrix)
            for b in ATTR_BLOCKS:
                m = np.mean([contrib_c[c][b] for c in contrib_c], axis=0)
                d = float(np.max(np.abs(m - contrib_g[b])))
                assert d < 1e-8, (b, d)
            # top-K sets
            glob_top = {b: set(np.argsort(contrib_g[b])[-K:].tolist())
                        for b in ATTR_BLOCKS}
            cls_top = {c: {b: set(np.argsort(contrib_c[c][b])[-K:].tolist())
                           for b in ATTR_BLOCKS} for c in contrib_c}
            classes = sorted(contrib_c)
            J_b = {}
            for b in ATTR_BLOCKS:
                pairs = [jaccard(cls_top[c1][b], cls_top[c2][b])
                         for i, c1 in enumerate(classes)
                         for c2 in classes[i + 1:]]
                J_b[b] = float(np.mean(pairs))
            rng0 = np.random.default_rng(RAND_SEEDS[0])
            J0_b = {}
            for b in ATTR_BLOCKS:
                js = []
                for _ in range(N_RAND_PAIRS):
                    s1 = rng0.choice(H, K, replace=False)
                    s2 = rng0.choice(H, K, replace=False)
                    js.append(jaccard(s1, s2))
                J0_b[b] = float(np.mean(js))
            J = float(np.mean([J_b[b] for b in ATTR_BLOCKS]))
            J0 = float(np.mean([J0_b[b] for b in ATTR_BLOCKS]))
            v1, ratio = verdict_v1(J, J0)
            # KO arms
            r_nat = ko_r(model, mat, None)
            rngs = {s: np.random.default_rng(s) for s in RAND_SEEDS}
            rands = {s: {b: set(rngs[s].choice(H, K, replace=False)
                             .tolist()) for b in ATTR_BLOCKS}
                     for s in RAND_SEEDS}
            arms = dict(
                glob={b: sorted(glob_top[b]) for b in ATTR_BLOCKS},
                neg={b: sorted(np.argsort(contrib_g[b])[:K].tolist())
                     for b in ATTR_BLOCKS},
                **{f'rand{s}': {b: sorted(rands[s][b]) for b in ATTR_BLOCKS}
                   for s in RAND_SEEDS})
            drops = {}
            for name, km in arms.items():
                r_a = ko_r(model, mat, km)
                drops[name] = drop_mean(r_nat, r_a)
            d_rand = float(np.mean([drops[f'rand{s}'] for s in RAND_SEEDS]))
            drops_s = dict(glob=round(drops['glob'], 4),
                           cls=None, neg=round(drops['neg'], 4),
                           rand=round(d_rand, 4))
            # KO-CLS: per-class KO, effect measured on the FULL 64-row
            # matrix (class-c rows replaced by their KO'd versions) —
            # single-class r is degenerate (eta-squared triviality)
            caps_nat, _ = p6x.forward_cap(
                model, mat['prompts'], mat['spans'], mat['labels'],
                list(JUDGE_WIN), need_full=False)
            ds = []
            for c in classes:
                rows_c = [i for i, l in enumerate(mat['labels']) if l == c]
                rows_rc = [mat['rows'][i] for i in rows_c]
                spans_c = [mat['spans'][i] for i in rows_c]
                km = {b: sorted(cls_top[c][b]) for b in ATTR_BLOCKS}
                caps_c, _ = p6x.forward_cap(
                    model, [r['prompt'] for r in rows_rc], spans_c,
                    [c] * len(rows_rc), list(JUDGE_WIN), ko_map=km,
                    need_full=False)
                mixed = {b: caps_nat[(b, 'AM')].copy() for b in JUDGE_WIN}
                for b in JUDGE_WIN:
                    mixed[b][rows_c] = caps_c[(b, 'AM')]
                r_mix = {b: p6x.r_of(mixed[b], mat['labels'])
                         for b in JUDGE_WIN}
                ds.append(drop_mean(
                    {b: p6x.r_of(caps_nat[(b, 'AM')], mat['labels'])
                     for b in JUDGE_WIN}, r_mix))
            drops['cls'] = float(np.mean(ds))
            drops_s['cls'] = round(drops['cls'], 4)
            v2, adv = verdict_v2(dict(glob=drops['glob'],
                                      cls=drops['cls'],
                                      rand=d_rand))
            v3 = verdict_v3(dict(neg=drops['neg'], rand=d_rand))
            body = dict(
                verdict=dict(V1=v1, V2=v2, V3=v3),
                prereg='research/glm5/docs/'
                       'P6AE_RECOVERY_NEURONS_PREREG_v1.md',
                K=K, H=H, jaccard=round(J, 4),
                jaccard_rand=round(J0, 4), ratio=ratio,
                J_by_block={str(b): round(v, 4) for b, v in J_b.items()},
                drops=drops_s,
                supp_note='neg=global top-K negative, cls=per-class '
                          'top-K own-class KO (16 forwards)')
            res[tag] = body
            print(f"{tag} V1={v1}(r={ratio}) J={J:.4f} J0={J0:.4f} "
                  f"V2={v2}(adv={adv}) V3={v3} "
                  f"drops={drops_s}", flush=True)
    finally:
        model.close()
    out = res['A'] if smoke else res
    (OUT / ('smoke_report.json' if smoke else 'report.json')).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    return out


def selftest():
    a, b = {1, 2, 3}, {2, 3, 4}
    assert abs(jaccard(a, b) - 2 / 4) < 1e-9
    assert verdict_v1(0.05, 0.01)[0] == 'SHARED-RECOVERY-SET'
    assert verdict_v1(0.012, 0.01)[0] == 'CLASS-RECOVERY-SETS'
    assert verdict_v1(0.02, 0.01)[0] == 'PARTIAL-SHARED'
    assert verdict_v2(dict(glob=0.02, cls=0.05, rand=0.005))[0] == \
        'CLASS-SCAUSED'
    assert verdict_v2(dict(glob=0.05, cls=0.03, rand=0.005))[0] == \
        'GLOBALLY-CAUSED'
    assert verdict_v3(dict(neg=0.006, rand=0.005)) == 'REPLICATED'
    assert verdict_v3(dict(neg=0.05, rand=0.005)) == 'NOT-REPLICATED'
    # balanced class-mean consistency (synthetic)
    contrib_g = {4: np.array([1.0, 2.0, 3.0, 4.0])}
    contrib_c = {0: {4: np.array([1.0, 2.0, 3.0, 4.0])},
                 1: {4: np.array([1.0, 2.0, 3.0, 4.0])}}
    m = np.mean([contrib_c[c][4] for c in contrib_c], axis=0)
    assert np.max(np.abs(m - contrib_g[4])) < 1e-9
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
