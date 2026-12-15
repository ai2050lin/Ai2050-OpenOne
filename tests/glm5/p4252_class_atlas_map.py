"""P4252 - CLASS_ATLAS_MAP pass 1: offline 18-node angle atlas (zero GPU).

Data: P4246 frozen all-layer states (tests/glm5/result/p4246_hier_strip).
Protocol: exact reuse of P4246 strip_axes / tree_distance (G-ANC bit anchor).
Analyses (PREREG v1, frozen before main): global angle matrix (13 cls + 5 dom),
classical MDS k=2/3 + stress-1, average-linkage clustering ARI vs human domains,
PCA participation ratio, four-point tree-likeness + permutation null,
cross-model Mantel, layer profile L25-L39.
Gates: G-ANC rho reproduction (glm -0.23132 / qwen -0.23313, tol 0.005);
G-X Mantel rho >= 0.40. Treelikeness bands frozen in PREREG.
Verdict: ATLAS_{SHARED|DIVERGENT}_{TREELIKE|MIXED|EUCLIDEAN}.
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE]

import p4246_hier_strip as M46          # noqa: E402
import p4245_hierarchy_compress as P45  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4252_class_atlas_map')
SRC = os.path.join(HERE, 'result', 'p4246_hier_strip')
LAYERS = M46.LAYERS
LAST = LAYERS - 1
SEED = 4252
N_PERM = 2000
ANC_TOL = 0.005
GX_GATE = 0.40
FROZEN_RHO = {'glm': -0.23131692868534973, 'qwen': -0.23312961548255665}
TREE_BANDS = (0.10, 0.25)

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines():
    with open(os.path.join(RES, 'main_console.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


def angle_d(u, v):
    c = float(np.dot(u, v) / ((np.linalg.norm(u) * np.linalg.norm(v)) + 1e-12))
    return float(np.arccos(np.clip(abs(c), -1.0, 1.0))), c


def node_sets(bundle):
    """Node list MUST match P4246 enumeration order (all_axes_nodes:
    domains first, then classes) — P45.spearman uses ordinal tie ranks,
    so rho is enumeration-order dependent under the heavy ties of
    tree_distance (values 1..4). G-ANC anchor requires this exact order."""
    cls_axis, dom_axis, _ec, _ed, _anc = M46.strip_axes(bundle)
    nodes = P45.all_axes_nodes(P45.HIER, list(P45.HIER.keys()))
    amap = {nd: (dom_axis[nd[1]] if nd[0] == 'dom' else cls_axis[nd[2]])
            for nd in nodes}
    return nodes, amap


def angle_matrix(nodes, amap):
    n = len(nodes)
    D = np.zeros((n, n))
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                a, c = angle_d(amap[nodes[i]], amap[nodes[j]])
                D[i, j], C[i, j] = a, c
    return D, C


def classical_mds(D, k):
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:k]
    coords = V[:, idx] * np.sqrt(np.maximum(w[idx], 0.0))
    dhat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    off = ~np.eye(n, dtype=bool)
    stress1 = float(np.sqrt(((D[off] - dhat[off]) ** 2).sum() / (D[off] ** 2).sum()))
    return coords, stress1


def ari(labels_a, labels_b):
    import collections as _c
    n = len(labels_a)
    ca, cb = _c.Counter(labels_a), _c.Counter(labels_b)
    cross = _c.Counter(zip(labels_a, labels_b))
    si = sum(v * (v - 1) for v in cross.values()) / 2
    sa = sum(v * (v - 1) for v in ca.values()) / 2
    sb = sum(v * (v - 1) for v in cb.values()) / 2
    tot = n * (n - 1) / 2
    exp = sa * sb / tot
    maxi = (sa + sb) / 2
    if maxi == 0:
        return 1.0
    return float((si - exp) / (maxi - exp))


def avg_link_cut(D, k):
    """Deterministic average-linkage agglomerative, cut at k clusters."""
    n = len(D)
    groups = [[i] for i in range(n)]
    while len(groups) > k:
        best, ba, bb = None, -1, -1
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                vals = [D[a, b] for a in groups[i] for b in groups[j]]
                m = float(np.mean(vals))
                if best is None or m < best:
                    best, ba, bb = m, i, j
        groups[ba] = groups[ba] + groups[bb]
        del groups[bb]
    lab = [0] * n
    for gi, g in enumerate(groups):
        for i in g:
            lab[i] = gi
    return lab


def four_point(D):
    n = len(D)
    viol = []
    for q in itertools.combinations(range(n), 4):
        dsums = []
        for (a, b), (c, d) in zip([(0, 1), (0, 2), (0, 3)],
                                  [(2, 3), (1, 3), (1, 2)]):
            dsums.append(D[q[a], q[b]] + D[q[c], q[d]])
        viol.append(max(dsums) - min(dsums))
    return np.array(viol)


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def q3_pooled(nodes, amap, rng_seed=SEED + 2, n_perm=M46.N_PERM_Q3):
    amap_u = {k: v / (np.linalg.norm(v) + 1e-12) for k, v in amap.items()}
    pairs = []
    for i, j in itertools.combinations(range(len(nodes)), 2):
        a, b = nodes[i], nodes[j]
        c = abs(float(amap_u[a] @ amap_u[b]))
        pairs.append((c, float(P45.tree_distance(a, b))))
    cs = np.array([p[0] for p in pairs])
    ds = np.array([p[1] for p in pairs])
    rho = P45.spearman(cs, ds)
    rng = np.random.default_rng(rng_seed)
    n_le = sum(1 for _ in range(n_perm)
               if P45.spearman(cs, rng.permutation(ds)) <= rho)
    p = (n_le + 1) / (n_perm + 1)
    return rho, p, len(pairs)


def q3_pooled_cos(nodes, amap):
    """Cosine (not |cos|) variant, signed — descriptive secondary."""
    amap_u = {k: v / (np.linalg.norm(v) + 1e-12) for k, v in amap.items()}
    cs, ds = [], []
    for i, j in itertools.combinations(range(len(nodes)), 2):
        a, b = nodes[i], nodes[j]
        cs.append(float(amap_u[a] @ amap_u[b]))
        ds.append(float(P45.tree_distance(a, b)))
    return P45.spearman(np.array(cs), np.array(ds))


def analyze(tag, layer=LAST):
    bundle = M46.load_bundle(SRC, tag, layer)
    nodes, amap = node_sets(bundle)
    out = {}
    # G-ANC
    rho, p, npair = q3_pooled(nodes, amap)
    out['g_anc'] = dict(rho=rho, frozen=FROZEN_RHO[tag],
                        dev=abs(rho - FROZEN_RHO[tag]),
                        pass_=abs(rho - FROZEN_RHO[tag]) <= ANC_TOL,
                        p=p, n_pairs=npair)
    log(f'{tag} L{layer} G-ANC rho={rho:.5f} (frozen {FROZEN_RHO[tag]:.5f}) '
        f'dev={out["g_anc"]["dev"]:.2e}')
    # A1 matrices
    D, C = angle_matrix(nodes, amap)
    out['sec_signed_cos_tree_rho'] = q3_pooled_cos(nodes, amap)
    # A2 MDS
    for k in (2, 3):
        coords, s1 = classical_mds(D, k)
        out[f'a2_mds{k}_stress1'] = s1
        if k == 2:
            out['a2_mds2_coords'] = {str(nodes[i]): [float(x) for x in coords[i]]
                                     for i in range(len(nodes))}
    # A3 clustering ARI
    dom_of = [nd[1] for nd in nodes]
    lab = avg_link_cut(D, 5)
    out['a3_ari_k5_domains'] = ari(lab, dom_of)
    out['a3_clusters_k5'] = {str(nodes[i]): lab[i] for i in range(len(nodes))}
    lab3 = avg_link_cut(D, 3)
    top3 = {'自然物': 0, '人工物': 1, '抽象概念': 2}
    human3 = [top3['抽象概念' if d in ('抽象概念',) else
                   '人工物' if d in ('人工物',) else '自然物'] for d in dom_of]
    out['a3_ari_k3_superdomains'] = ari(lab3, human3)
    # A4 PCA
    A = np.stack([amap[nd] for nd in nodes], 0)
    A = A - A.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    ev = S ** 2 / (S ** 2).sum()
    pr = float((ev.sum() ** 2) / (ev ** 2).sum())
    out['a4_participation_ratio'] = pr
    out['a4_top3_ev'] = [float(x) for x in ev[:3]]
    # A5 four-point
    v = four_point(D)
    off = D[~np.eye(len(D), dtype=bool)]
    ratio = float(np.median(v) / np.median(off))
    rng = np.random.default_rng(SEED)
    n_hi = 0
    for _ in range(N_PERM):
        perm = rng.permutation(len(D))
        vp = four_point(D[np.ix_(perm, perm)])
        if float(np.median(vp) / np.median(off)) >= ratio:
            n_hi += 1
    out['a5_tree_viol_ratio'] = ratio
    out['a5_tree_null_p'] = (n_hi + 1) / (N_PERM + 1)
    if ratio < TREE_BANDS[0]:
        tv = 'TREELIKE'
    elif ratio <= TREE_BANDS[1]:
        tv = 'MIXED'
    else:
        tv = 'EUCLIDEAN'
    out['a5_tree_band'] = tv
    log(f'{tag} stress1(k2)={out["a2_mds2_stress1"]:.3f} ARI(k5)={out["a3_ari_k5_domains"]:.3f} '
        f'PR={pr:.2f} tree_viol={ratio:.3f} (p={out["a5_tree_null_p"]:.4f}) -> {tv}')
    out['a1_matrix'] = {f'{nodes[i]}|{nodes[j]}': float(C[i, j])
                        for i, j in itertools.combinations(range(len(nodes)), 2)}
    return out, nodes, D, C


def layer_profile(tag):
    prof = {}
    for l in range(25, LAST + 1):
        bundle = M46.load_bundle(SRC, tag, l)
        nodes, amap = node_sets(bundle)
        rho, _p, _n = q3_pooled(nodes, amap, rng_seed=SEED + l)
        prof[f'L{l}'] = float(rho)
    return prof


def mantel(out_g, out_q, nodes):
    keys = [f'{nodes[i]}|{nodes[j]}'
            for i, j in itertools.combinations(range(len(nodes)), 2)]
    # angle (not cos) for mantel: rebuild from cos matrices
    ag = np.array([np.arccos(np.clip(abs(out_g['a1_matrix'][k]), -1, 1)) for k in keys])
    aq = np.array([np.arccos(np.clip(abs(out_q['a1_matrix'][k]), -1, 1)) for k in keys])
    rho = spearman(ag, aq)
    rng = np.random.default_rng(SEED + 99)
    n_ge = sum(1 for _ in range(N_PERM)
               if spearman(aq, rng.permutation(ag)) >= rho)
    return rho, (n_ge + 1) / (N_PERM + 1)


def main():
    os.makedirs(RES, exist_ok=True)
    rep = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(seed=SEED, n_perm=N_PERM, anc_tol=ANC_TOL,
                           gx_gate=GX_GATE, tree_bands=TREE_BANDS,
                           source='p4246_hier_strip frozen states', zero_gpu=True))
    outs = {}
    for tag in ('glm', 'qwen'):
        out, nodes, D, C = analyze(tag)
        outs[tag] = out
        rep[tag] = out
        rep[f'layer_profile_{tag}'] = layer_profile(tag)
        np.save(os.path.join(RES, f'angle_D_{tag}.npy'), D)
        rep[f'verdict_{tag}'] = f'ATLAS_{out["a5_tree_band"]}'
        if not out['g_anc']['pass_']:
            rep[f'verdict_{tag}'] = 'REPL_BREAK'
            log(f'{tag} G-ANC FAIL dev={out["g_anc"]["dev"]:.4f} -> REPL_BREAK')
    # cross-model (use glm node order)
    b = M46.load_bundle(SRC, 'glm', LAST)
    nodes, _ = node_sets(b)
    mx, p = mantel(outs['glm'], outs['qwen'], nodes)
    rep['a6_mantel'] = dict(rho=mx, p=p, gate=GX_GATE,
                            pass_=bool(mx >= GX_GATE))
    gx = 'SHARED' if mx >= GX_GATE else 'DIVERGENT'
    base_tv = outs['glm']['a5_tree_band']
    rep['verdict'] = f'ATLAS_{gx}_{base_tv}'
    log(f'VERDICT {rep["verdict"]} mantel_rho={mx:.3f} p={p:.4f}')
    with open(os.path.join(RES, 'report_main.json'), 'w', encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    save_lines()
    return rep


def selftest():
    rng = np.random.default_rng(0)
    # synthetic tree-consistent 6-node geometry: build axes whose angles
    # match tree distances of a known 2-domain, 2+2 class hierarchy
    fake = {'域A': {'classes': {'类1': ['e1', 'e2'], '类2': ['e3', 'e4']}},
            '域B': {'classes': {'类3': ['e5', 'e6']}}}
    real_H = P45.HIER
    P45.HIER = fake
    H = 32
    try:
        # place unit axes with designed angles: dom axes orthogonal-ish,
        # class axes at 20 deg from own dom, 70 deg across
        def u(theta_deg, seed):
            v = rng.normal(size=H)
            v /= np.linalg.norm(v)
            return v
        axes = {}
        # simple construction: random unit vectors, then verify pipeline runs
        bundle = {'leaf': {f'e{i}': rng.normal(size=H) for i in range(1, 7)},
                  'dom': {f'e{i}': rng.normal(size=H) for i in range(1, 7)},
                  'base': {}, 'super': {}, 'ctrl': {},
                  'anch1': {f'e{i}': rng.normal(size=H) for i in range(1, 7)},
                  'anch2': {f'e{i}': rng.normal(size=H) for i in range(1, 7)}}
        cls_axis, dom_axis, _ec, _ed, _anc = M46.strip_axes(bundle)
        assert len(cls_axis) == 3 and len(dom_axis) == 2
        nodes, amap = node_sets(bundle)
        assert len(nodes) == 5
        D, C = angle_matrix(nodes, amap)
        assert D.shape == (5, 5) and np.all(np.isfinite(D))
        assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)
        coords, s1 = classical_mds(D, 2)
        assert coords.shape == (5, 2) and 0 <= s1 < 1.5
        lab = avg_link_cut(D, 2)
        assert sorted(lab) == [0, 0, 0, 1, 1]
        a = ari(lab, [0, 0, 0, 0, 1] + [1])
        assert -1.0 <= a <= 1.0
        v = four_point(D)
        assert len(v) == 5
        rho, p, npair = q3_pooled(nodes, amap, rng_seed=1, n_perm=50)
        assert npair == 10 and -1 <= rho <= 1 and 0 <= p <= 1
        # frozen anchor parse
        assert abs(FROZEN_RHO['glm'] - (-0.23131692868534973)) < 1e-12
    finally:
        P45.HIER = real_H
    # G-ANC path against real frozen data at LAST layer (1 model, HIER restored)
    b = M46.load_bundle(SRC, 'glm', LAST)
    nds, am = node_sets(b)
    r3, _pp, n3 = q3_pooled(nds, am, rng_seed=SEED + 2)
    assert n3 == 153, n3
    assert abs(r3 - FROZEN_RHO['glm']) <= ANC_TOL, r3
    log(f'selftest OK (G-ANC glm dev={abs(r3 - FROZEN_RHO["glm"]):.2e})')
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'main', 'freeze'], required=True)
    args = ap.parse_args()
    if args.stage == 'selftest':
        os.makedirs(RES, exist_ok=True)
        ok = selftest()
        with open(os.path.join(RES, 'selftest_console.log'), 'a', encoding='utf-8') as fh:
            fh.write('\n'.join(log_lines) + '\n')
        sys.exit(0 if ok else 1)
    elif args.stage == 'freeze':
        os.makedirs(RES, exist_ok=True)
        recs = {}
        for p in (__file__, os.path.join(os.path.dirname(__file__), 'p4252_PREREG_v1.md')):
            recs[os.path.basename(p)] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
        with open(os.path.join(RES, 'freeze_sha256.txt'), 'w', encoding='utf-8') as fh:
            for k, v in recs.items():
                fh.write(f'{k} {v}\n')
        print(json.dumps(recs, indent=1))
    else:
        main()
