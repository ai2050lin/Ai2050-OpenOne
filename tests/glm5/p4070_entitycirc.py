"""P4070 entity-level circularity test (zero GPU, glm4-9b frozen
states). Does the entity op (Q0ISA-Q0BASE at L34) carry the entity's
own surface-token readout (circularity-prone), and is the signal
non-circular -- readable from same-class PEER entity ops (LOEO)?
lm_head readout per P4048 frozen recipe.

Stages: selftest | main
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]

RES = ROOT / 'tests/glm5/result/p4070_entitycirc'
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
TOK_PATH = ROOT / 'models/hf/glm4-9b-chat-hf'
LM_FILE = TOK_PATH / 'model-00004-of-00004.safetensors'
LM_KEY = 'lm_head.weight'
MAIN_L = 34
N_RAND = 2000
N_PERM = 2000
TOPK = 100
SEED = 4070


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_data():
    m = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    idx = {k: i for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in m['pairs']}
    es = sorted(e2c)
    classes = sorted(set(e2c.values()))
    ce = {c: sorted(e for e in es if e2c[e] == c) for c in classes}
    return m, idx, e2c, es, classes, ce


def load_lmhead():
    from safetensors.torch import safe_open
    with safe_open(str(LM_FILE), framework='pt') as f:
        W = f.get_tensor(LM_KEY)
    return W.float().numpy()


def entity_vocab(tok, es):
    wids = {}
    for e in es:
        ids = tok.encode(e, add_special_tokens=False)
        assert len(ids) >= 1, e
        wids[e] = sorted(set(ids))
    return wids


def topk_counts(U, Wsets, k=TOPK):
    """U: (n_dir, V) projection scores (higher = enriched).
    Returns (n_dir, n_sets) counts of wordset tokens in top-k."""
    n, V = U.shape
    part = np.argpartition(-U, k, axis=1)[:, :k]
    out = np.zeros((n, len(Wsets)), dtype=np.int64)
    for si, ids in enumerate(Wsets):
        m = np.zeros(V, dtype=bool)
        m[list(ids)] = True
        out[:, si] = m[part].sum(axis=1)
    return out


def zscore(obs, null):
    sd = null.std()
    if sd < 1e-6:
        return None
    return float((obs - null.mean()) / sd)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def analyze_L(st24, idx, e2c, es, classes, ce, wids, W32, L):
    h = np.asarray(st24[L], dtype=np.float64)
    ops = {e: h[idx[f'Q0ISA|{e}']] - h[idx[f'Q0BASE|{e}']]
           for e in es}
    O = np.stack([ops[e] for e in es])
    O = O / np.maximum(np.linalg.norm(O, axis=1, keepdims=True), 1e-12)
    n = len(es)
    e2i = {e: i for i, e in enumerate(es)}
    # A1 class structure
    rin, rout = [], []
    for i in range(n):
        for j in range(i + 1, n):
            c = float(O[i] @ O[j])
            (rin if e2c[es[i]] == e2c[es[j]] else rout).append(c)
    r_in, r_out = float(np.mean(rin)), float(np.mean(rout))
    rng = np.random.default_rng(SEED + L)
    ec_arr = np.array([classes.index(e2c[e]) for e in es])
    diffs = []
    for _ in range(N_PERM):
        lp = ec_arr[rng.permutation(n)]
        ri, ro = [], []
        for i in range(n):
            for j in range(i + 1, n):
                c = float(O[i] @ O[j])
                (ri if lp[i] == lp[j] else ro).append(c)
        diffs.append(np.mean(ri) - np.mean(ro))
    diffs = np.array(diffs)
    p_cls = float((diffs >= (r_in - r_out)).mean())
    # directions
    D_own = np.stack([ops[e] / np.linalg.norm(ops[e])
                      for e in es])                       # (36, H)
    D_peer = []
    D_cross = []
    for i, e in enumerate(es):
        c = e2c[e]
        peers = [x for x in ce[c] if x != e]
        d = ops[peers[0]] + ops[peers[1]]
        D_peer.append(d / np.linalg.norm(d))
        others = [x for x in es if e2c[x] != c]
        pick = rng.choice(len(others), 2, replace=False)
        dc = ops[others[pick[0]]] + ops[others[pick[1]]]
        D_cross.append(dc / np.linalg.norm(dc))
    D_peer = np.stack(D_peer)
    D_cross = np.stack(D_cross)
    Wsets = [np.asarray(wids[e], dtype=int) for e in es]
    V = W32.shape[0]
    # percentile metric (P4059 set_score flavor): mean over wordset
    # tokens of (fraction of vocab below best token). Continuous nulls.
    def pct_of_row(lg, ids):
        # mean-token percentile: null mean = 0.5 for any wordset size
        # (best-token metric has inflated baseline E[max of k uniforms])
        return float(np.mean([int((lg < lg[t]).sum()) for t in ids])) / V

    # null: random unit dirs in H
    R = rng.standard_normal((N_RAND, W32.shape[1]))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    U_null = (R @ W32.T).astype(np.float32)        # (N_RAND, V)
    ordm = np.argsort(U_null, axis=1)
    rankm = np.empty(U_null.shape, dtype=np.int32)
    np.put_along_axis(rankm, ordm,
                      np.arange(V, dtype=np.int32)[None, :], axis=1)
    del ordm
    pct_null = np.stack([rankm[:, ids].mean(axis=1).astype(np.float64)
                         / V for ids in Wsets], axis=1)  # (N_RAND, 36)
    del U_null, rankm
    U_own = (D_own @ W32.T).astype(np.float32)
    U_peer = (D_peer @ W32.T).astype(np.float32)
    U_cross = (D_cross @ W32.T).astype(np.float32)
    z_own, z_peer, z_cross = [], [], []
    for i in range(n):
        ids = Wsets[i]
        po = pct_of_row(U_own[i], ids)
        pp = pct_of_row(U_peer[i], ids)
        pc = pct_of_row(U_cross[i], ids)
        z_own.append(zscore(po, pct_null[:, i]))
        z_peer.append(zscore(pp, pct_null[:, i]))
        z_cross.append(zscore(pc, pct_null[:, i]))
    del U_own, U_peer, U_cross
    def agg(zs):
        if any(z is None for z in zs):
            return None
        return float(np.median(zs)), float(np.mean(zs))
    return dict(r_in=r_in, r_out=r_out, p_cls=p_cls,
                z_own=agg(z_own), z_peer=agg(z_peer),
                z_cross=agg(z_cross), degen=any(
                    z is None for z in z_own + z_peer + z_cross))


def class_op_anchor(st24, idx, e2c, es, classes, ce, L=MAIN_L):
    """trap2: exact P53 recipe identity. P53.load_axis centers h by the
    global state mean (cancels in the ISA-BASE difference) and SVDs the
    12 class op rows WITHOUT further centering; my pipeline must
    reproduce Vt[0] == u53 exactly (|cos-1| < 1e-6)."""
    h = np.asarray(st24[L], dtype=np.float64)
    rows = []
    for c in classes:
        isa = np.mean([h[idx[f'Q0ISA|{e}']] for e in ce[c]], axis=0)
        base = np.mean([h[idx[f'Q0BASE|{e}']] for e in ce[c]], axis=0)
        rows.append(isa - base)
    M = np.stack(rows)
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    a = Vt[0]
    import p4053_causaxis as P53
    u53, _ = P53.load_axis()
    med = float(np.median(np.abs(M @ u53)))
    return float(abs(cos(a, u53))), med


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    nC, nE, H = 12, 3, 128
    V = 5000
    classes = [f'c{i}' for i in range(nC)]
    es = [f'ent{i}' for i in range(nC * nE)]
    e2c = {es[i]: classes[i // nE] for i in range(len(es))}
    # class-specific shared direction + own-token directions per entity
    G = {}
    for c in classes:
        t = rng.standard_normal(H)
        G[c] = t / np.linalg.norm(t)
    # all rows unit-scale so random dirs rarely dominate
    W = rng.standard_normal((V, H))
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    own_tok = {}
    wsets = []
    for i, e in enumerate(es):
        t = rng.standard_normal(H)
        t /= np.linalg.norm(t)
        own_tok[e] = t
        ids_i = [i * 20 + 10 + j for j in range(20)]  # 20 tok/entity
        for j, tid in enumerate(ids_i):
            e_j = rng.standard_normal(H)
            e_j /= np.linalg.norm(e_j)
            r = 0.4 * t + 0.92 * e_j
            W[tid] = r / np.linalg.norm(r)
        wsets.append(ids_i)
    ops = []
    for i, e in enumerate(es):
        ops.append(3.0 * G[e2c[e]] + 0.05 * rng.standard_normal(H)
                   + 3.0 * own_tok[e])
    O = np.stack(ops)
    On = O / np.linalg.norm(O, axis=1, keepdims=True)
    rin = [float(On[i] @ On[j]) for i in range(len(es))
           for j in range(i + 1, len(es))
           if e2c[es[i]] == e2c[es[j]]]
    rout = [float(On[i] @ On[j]) for i in range(len(es))
            for j in range(i + 1, len(es))
            if e2c[es[i]] != e2c[es[j]]]
    assert np.mean(rin) > np.mean(rout) + 0.3, 'trap1 class structure'
    # own-op enrichment (percentile metric, same as analyze_L)
    U_own = (O @ W.T).astype(np.float32)
    R = rng.standard_normal((300, H))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    U_null = (R @ W.T).astype(np.float32)
    z_own = []
    for i in range(len(es)):
        ids = np.asarray(wsets[i], dtype=int)
        po = float(np.mean([int((U_own[i] < U_own[i][t]).sum())
                            for t in ids])) / V
        pn = np.array([np.mean([(U_null[r] < U_null[r][t]).sum()
                                for t in ids]) for r in range(300)]) / V
        z_own.append(zscore(po, pn))
    assert min(z_own) > 3, f'trap1 own-op z={min(z_own)}'
    # peer direction (classmates share g but not own token): own token
    # should NOT be strongly enriched via peers -> z_peer small-ish
    log(f'trap1 synthetic: r_in={np.mean(rin):.3f} '
        f'r_out={np.mean(rout):.3f} min z_own={min(z_own):.1f}')
    log('selftest ALL PASS (trap2/trap3 = main-stage anchors)')


def run_main():
    log('main begin (zero GPU)')
    m, idx, e2c, es, classes, ce = load_data()
    st24 = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    W32 = load_lmhead()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOK_PATH),
                                        trust_remote_code=True)
    wids = entity_vocab(tok, es)
    # trap2: axis anchor
    cos_a, med = class_op_anchor(st24, idx, e2c, es, classes, ce)
    log(f'trap2 axis anchor: cos={cos_a:.6f} op-align med={med:.3f}')
    assert abs(cos_a - 1.0) < 1e-6, 'trap2 recipe identity failed'
    # trap3: P4059 frozen GLM B_pos replication (L35, 4030 axis, setB)
    import p4059_readperm as P59
    u59 = P59.load_axis_glm(35)
    r59 = json.loads((ROOT / 'tests/glm5/result/p4059_readperm/'
                      'report_main.json').read_text(encoding='utf-8'))
    setB = r59['meta']['setB']
    word_ids = [tok.encode(w, add_special_tokens=False)
                for w in setB]
    lg59 = W32 @ u59.astype(np.float32)
    pct59 = P59.set_score(lg59, word_ids)
    anchor59 = r59['glm']['B_pos']['pct']
    log(f'trap3 P4059 B_pos pct: {pct59:.5f} vs frozen {anchor59:.5f}')
    assert abs(pct59 - anchor59) < 0.005, 'trap3 P4059 anchor failed'

    res = {'meta': {'phase': 4070, 'layer': MAIN_L, 'n_entities': len(es)},
           'trap3_p4059_B_pos_pct': round(float(pct59), 5)}
    prof = {}
    for L in (20, 24, 26, 28, 30, 32, 34, 36, 38):
        a = analyze_L(st24, idx, e2c, es, classes, ce, wids, W32, L)
        prof[L] = {k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in a.items() if k not in
                   ('z_own', 'z_peer', 'z_cross')}
        for nm in ('z_own', 'z_peer', 'z_cross'):
            prof[L][nm] = (round(a[nm][0], 2) if a[nm] else None,
                           round(a[nm][1], 2) if a[nm] else None)
        log(f'L{L}: r_in={a["r_in"]:.3f} r_out={a["r_out"]:.3f} '
            f'p={a["p_cls"]:.4f} z_own={prof[L]["z_own"]} '
            f'z_peer={prof[L]["z_peer"]} z_cross={prof[L]["z_cross"]}')
    res['profile'] = {str(k): v for k, v in prof.items()}
    a34 = analyze_L(st24, idx, e2c, es, classes, ce, wids, W32, MAIN_L)
    g_e3 = bool(a34['r_in'] > a34['r_out'] and a34['p_cls'] < 0.01)
    z_own = a34['z_own'][0] if a34['z_own'] else None
    z_peer = a34['z_peer'][0] if a34['z_peer'] else None
    z_cross = a34['z_cross'][0] if a34['z_cross'] else None
    g_e1 = bool(z_own is not None and z_own >= 2)
    g_e2 = bool(z_peer is not None and z_peer >= 2
                and (z_cross is None or z_cross < 2))
    if a34['degen']:
        combo = 'DEGENERATE_NULL'
    elif g_e2:
        combo = 'ENTITY_PEER_NONCIRC'
    elif g_e1:
        combo = 'ENTITY_CIRCULAR_ONLY'
    else:
        combo = 'NO_ENTITY_READOUT'
    verdict = ('CLASS_STRUCT_ENTITY_LEVEL|' if g_e3
               else 'NO_CLASS_STRUCT|') + combo
    res['gates'] = {'G-E1_own': g_e1, 'G-E2_peer_noncirc': g_e2,
                    'G-E3_class_struct': g_e3}
    res['verdict'] = verdict
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f'verdict={verdict}')
    log('main done')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    run_selftest() if a.stage == 'selftest' else run_main()
