"""P4293 EK_VS_AXIS: ek interaction field vs centroid axis alignment.

Zero-GPU phase. Reuses P4284 frozen full-grid states (40, 832, 4096) and
P4246 strip axes. Tests whether the entity x class-word interaction field
(the largest interaction gear, 8.77%) aligns with the centroid axis mu_f,
refining P4284 AXIS_DIVERGENCE into either "binding-layer aligned" or
"divergence extended to the interaction level".

Usage: python p4293_ek_vs_axis.py --stage selftest|smoke|main
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4245_hierarchy_compress as P45   # noqa: E402
import p4246_hier_strip as M46           # noqa: E402
import p4252_class_atlas_map as M52      # noqa: E402

RES = os.path.join(HERE, 'result', 'p4293_ek_vs_axis')
SRC = os.path.join(HERE, 'result', 'p4284_element_factorial')

LAYERS = P45.LAYERS
W = 4096
BANDS = [('early', range(0, 17)), ('mid', range(17, 30)),
         ('late', range(30, 40))]
CLASSW = ['一种', '水果', '动物', '家电']
AXIS_MAP = {'水果': ('cls', '水果'), '动物': ('dom', '动物'),
            '家电': ('dom', '人工物')}
AXIS_GATE = 0.5
N_PERM = 2000
SEED = 4293
ANCHOR_TOL = 1e-6

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    log_lines.append(line)
    print(line, flush=True)


def report_save(name, obj):
    with open(os.path.join(RES, name), 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


# ------------------------------------------------------------- core math
def anova_ek(H):
    """f64 exact decomposition: m_e, m_k, int_ek from full grid H.

    H: (L, 4q, 13e, 4c, 4k, W) -> returns per-layer lists of f64 arrays.
    """
    Hf = H.astype(np.float64)
    m = Hf.mean(axis=(1, 2, 3, 4))
    m_e = Hf.mean(axis=(1, 3, 4)) - m[:, None, :]      # (L,13,W)
    m_k = Hf.mean(axis=(1, 2, 3)) - m[:, None, :]      # (L,4,W)
    G = Hf.mean(axis=(1, 3))                            # (L,13,4,W) e-k cells
    row = G.mean(axis=1, keepdims=True)                 # over e
    col = G.mean(axis=2, keepdims=True)                 # over k
    int_ek = G - row - col + m[:, None, None, :]        # (L,13,4,W)
    # conservation: int_ek sums to zero over both axes
    assert float(np.abs(int_ek.sum(axis=1)).max()) < 1e-9
    assert float(np.abs(int_ek.sum(axis=2)).max()) < 1e-9
    return m_e, m_k, int_ek


def cos_layer(v, axis):
    """Per-layer cos of v (L,W) vs axis (W,), both L2-normalized."""
    vn = np.linalg.norm(v, axis=1) + 1e-12
    an = np.linalg.norm(axis) + 1e-12
    return (v @ axis) / (vn * an)


def band_stats(cos_l):
    """cos_l: (L,) -> {band: median}."""
    out = {}
    for b, rng in BANDS:
        out[b] = float(np.median([cos_l[i] for i in rng]))
    return out


# ------------------------------------------------------------- main analysis
def build_axes():
    bundle = M46.load_bundle(M46.RES, 'glm', LAYERS - 1)
    cls_axis, dom_axis, ent_c, ent_d, anc = M46.strip_axes(bundle)
    return cls_axis, dom_axis


def entity_class_map():
    """ENTITIES order: (class, first_entity) per P4284 build_rows."""
    out = []
    for d, dd in P45.HIER.items():
        for c, lst in dd['classes'].items():
            out.append((d, c, lst[0]))
    assert len(out) == 13
    return out


def word_axis_vec(kind, name, cls_axis, dom_axis):
    amap = {'cls': cls_axis, 'dom': dom_axis}
    return amap[kind][name]


def ek_cosines(int_ek, ent_map, cls_axis, dom_axis):
    """Word-side and grid-side cos stats.

    Returns:
      word: {kw: {band: median over 13 entities of late-median cos}}
      grid39: (13*3,) late-median |cos| per cell (for null test)
      per_cell: {(ei, ki): {band: cos}} for layer spectra
    """
    word = {}
    per_cell = {}
    grid39 = []
    for ki, kw in enumerate(CLASSW[1:], start=1):
        kind, name = AXIS_MAP[kw]
        ax = word_axis_vec(kind, name, cls_axis, dom_axis)
        cells = []
        for ei, (dom, cls, ent) in enumerate(ent_map):
            cl = cos_layer(int_ek[:, ei, ki, :], ax)
            bs = band_stats(np.abs(cl))
            per_cell[(ei, ki)] = bs
            cells.append(bs['late'])
            grid39.append(bs['late'])
        word[kw] = dict(
            median=float(np.median(cells)),
            per_entity=[float(x) for x in cells],
            layers=cl.tolist())
    return word, np.array(grid39), per_cell


def axis_perm_null(int_ek, ent_map, cls_axis, dom_axis, rng):
    """N1: permute the 13 class-axis pairing (axis-label permutation).

    The word-side cos is invariant to entity permutation (P4284 lesson),
    so we permute the axis-entity CLASS pairing: entity ei gets the axis
    of class perm[ei]. For the word-side statistic we must also break the
    word-axis mapping; N1 targets S_grid: for each permuted pairing,
    compute 39-cell grid cos with wrong-class axes.
    """
    axes13 = []
    for dom, cls, ent in ent_map:
        v = cls_axis[cls]
        axes13.append(v / (np.linalg.norm(v) + 1e-12))
    A = np.stack(axes13, 0)                     # (13, W)
    n_ent = len(ent_map)
    stats = np.zeros(N_PERM)
    for p in range(N_PERM):
        perm = rng.permutation(n_ent)
        cells = []
        for ki in (1, 2, 3):
            for ei in range(n_ent):
                ax = A[perm[ei]]
                v = int_ek[30:40, ei, ki, :].astype(np.float64)
                vn = np.linalg.norm(v, axis=1) + 1e-12
                an = np.linalg.norm(ax) + 1e-12
                cl = np.abs(v @ ax) / (vn * an)
                cells.append(float(np.median(cl)))
        stats[p] = np.median(cells)
    return stats


def rand_dir_null(n_grid=39, seed=SEED + 1):
    """N2: random-direction grid cos distribution."""
    rng = np.random.default_rng(seed)
    cells = np.zeros((n_grid, N_PERM))
    for p in range(N_PERM):
        a = rng.standard_normal(W)
        a /= np.linalg.norm(a)
        b = rng.standard_normal(W)
        b /= np.linalg.norm(b)
        c = float(abs(a @ b))
        cells[:, p] = c
    return cells.mean(0)  # per-perm grid median proxy (all cells same dist)


# ------------------------------------------------------------- selftest
def selftest():
    log('--- selftest begin')
    L = 40
    rng = np.random.default_rng(SEED)
    Wt = 64
    # st1: additive data -> int_ek == 0
    me = rng.standard_normal((L, 13, Wt))
    mk = rng.standard_normal((L, 4, Wt))
    H1 = (me[:, :, None, None, :] + mk[:, None, :, None, :])
    # extend to full 5-axis additive grid with q and c
    mq = rng.standard_normal((L, 4, Wt))
    mc = rng.standard_normal((L, 4, Wt))
    H1 = (mq[:, :, None, None, None, :] + me[:, None, :, None, None, :] +
          mc[:, None, None, :, None, :] + mk[:, None, None, None, :, :])
    _, _, int_ek = anova_ek(H1)
    assert float(np.abs(int_ek).max()) < 1e-9, 'st1 additive int_ek != 0'
    log('st1 PASS: additive -> int_ek == 0')

    # st2: known interaction recovery
    inter = rng.standard_normal((L, 13, 4, Wt))
    # make interaction sum-zero over e and k
    inter -= inter.mean(axis=1, keepdims=True)
    inter -= inter.mean(axis=2, keepdims=True)
    # note: double subtraction breaks exact zero-sum; enforce directly
    inter = inter - inter.mean(axis=1, keepdims=True) - \
        inter.mean(axis=2, keepdims=True) + inter.mean(axis=(1, 2),
                                                       keepdims=True)
    H2 = H1 + inter[:, None, :, None, :, :]
    _, _, int_ek2 = anova_ek(H2)
    dev = float(np.abs(int_ek2 - inter).max())
    assert dev < 1e-12, f'st2 recovery fail dev={dev}'
    log('st2 PASS: known interaction recovered')

    # st3: cos direction
    v = np.tile(np.array([3.0, 4.0] + [0.0] * (Wt - 2)), (L, 1))
    ax = np.zeros(Wt)
    ax[0] = 1.0
    c = cos_layer(v, ax)
    assert float(np.abs(c - 0.6).max()) < 1e-12, f'st3 fail {c[0]}'
    log('st3 PASS: cos direction (0.6 = 3/5)')

    # st4: axis-perm null breaks alignment (small sample)
    ent_map = [('d', 'c0', 'e0'), ('d', 'c1', 'e1'), ('d', 'c2', 'e2'),
               ('d', 'c3', 'e3')]
    cls_axis = {f'c{i}': np.eye(4)[i].repeat(16).astype(np.float64)
                for i in range(4)}
    dom_axis = {'d': np.ones(64)}
    # int_ek aligned to own class axis for e0 only
    ie = np.zeros((5, 4, 4, 64))
    ie[:, 0, 1, :] = np.eye(64)[0] * 3.0
    ie[:, 0, 1, :] += np.eye(64)[1] * 4.0
    r2 = np.random.default_rng(SEED + 7)
    A = np.stack([cls_axis[f'c{i}'] for i in range(4)], 0)
    own = float(np.median(np.abs(ie[0, 0, 1] @ A[0] / (
        np.linalg.norm(ie[0, 0, 1]) * np.linalg.norm(A[0])))))
    wrong = float(np.median(np.abs(ie[0, 0, 1] @ A[1] / (
        np.linalg.norm(ie[0, 0, 1]) * np.linalg.norm(A[1])))))
    assert own > wrong, 'st4 own-axis cos should exceed wrong-axis'
    log('st4 PASS: permuted axis breaks alignment')

    # st5: reshape order
    st = np.load(os.path.join(SRC, 'states_glm.npz'))['states']
    assert st.shape == (LAYERS, 832, W), st.shape
    H = st.reshape(LAYERS, 4, 13, 4, 4, W)
    assert H.shape[2] == 13 and H.shape[4] == 4
    # grid order: k is innermost -> row stride check via rebuild of row index
    idx = np.ravel_multi_index((0, 0, 0, 1), (4, 13, 4, 4))
    assert idx == 1, 'k innermost (stride 1)'
    idx2 = np.ravel_multi_index((0, 1, 0, 0), (4, 13, 4, 4))
    assert idx2 == 16, 'e stride 16'
    log('st5 PASS: reshape/grid order')
    log('--- selftest PASS (5 branches)')


# ------------------------------------------------------------- smoke
def smoke():
    log('--- smoke begin (GPU-free)')
    st = np.load(os.path.join(SRC, 'states_glm.npz'))['states']
    sub = st[:, :512, :]                        # first 512 rows (finite check)
    H = sub.reshape(LAYERS, 4, 8, 4, 4, W)
    _, _, int_ek = anova_ek(H)
    assert np.isfinite(int_ek).all()
    cls_axis, dom_axis = build_axes()
    assert len(cls_axis) == 13 and len(dom_axis) >= 5
    ent_map = entity_class_map()
    # single-cell cos end-to-end (entity 0 vs fruit axis)
    ax = word_axis_vec('cls', '水果', cls_axis, dom_axis)
    cl = cos_layer(int_ek[:, 0, 1, :], ax)
    assert np.isfinite(cl).all()
    log(f'smoke cell (e0,k=水果) late cos={float(np.median(cl[30:])):.4f}')
    log('--- smoke PASS')


# ------------------------------------------------------------- main
def main():
    t0 = time.time()
    log('--- main begin (zero GPU)')
    # G-ANCHOR: rebuild P4246 axes + reproduce P4284 word-side main cos
    bundle = M46.load_bundle(M46.RES, 'glm', LAYERS - 1)
    nodes, amap = M52.node_sets(bundle)
    D, C = M52.angle_matrix(nodes, amap)
    Df = np.load(os.path.join(M52.RES, 'angle_D_glm.npy'))
    dev = float(np.abs(D - Df).max())
    log(f'G-ANCHOR angle matrix dev={dev:.3e}')
    assert dev <= ANCHOR_TOL, f'G-ANCHOR FAIL dev={dev}'
    cls_axis, dom_axis, ent_c, ent_d, anc = M46.strip_axes(bundle)

    st = np.load(os.path.join(SRC, 'states_glm.npz'))['states']
    H = st.reshape(LAYERS, 4, 13, 4, 4, W)
    log('states loaded + reshaped')
    m_e, m_k, int_ek = anova_ek(H)
    log('ANOVA f64 done (conservation asserted)')

    ent_map = entity_class_map()

    # anchor: m_k vs axes (P4284 axis_cosines path)
    rep84 = json.load(open(os.path.join(SRC, 'report_main.json'),
                           encoding='utf-8'))
    med84 = rep84['axis_cos_median_per_word']
    mk_repro = {}
    for wi, kw in enumerate(CLASSW[1:], start=1):
        kind, name = AXIS_MAP[kw]
        ax = word_axis_vec(kind, name, cls_axis, dom_axis)
        cl = cos_layer(m_k[:, wi, :], ax)
        med = float(np.median([cl[i] for i in BANDS[2][1]]))
        mk_repro[kw] = med
        d = abs(med - med84[kw])
        log(f'anchor m_k cos {kw}: {med:.6f} vs P4284 {med84[kw]:.6f} '
            f'dev={d:.2e}')
        assert d <= ANCHOR_TOL, f'G-ANCHOR m_k dev={d}'
    log('G-ANCHOR PASS (angle matrix + m_k cos per word)')

    # ek observation
    word, grid39, per_cell = ek_cosines(int_ek, ent_map, cls_axis, dom_axis)
    for kw, d in word.items():
        log(f'ek word-side late median {kw}: {d["median"]:.4f}')
    s_ek = float(np.median([word[kw]['median'] for kw in CLASSW[1:]]))
    s_grid = float(np.median(grid39))
    log(f'S_ek={s_ek:.4f}  S_grid={s_grid:.4f}')

    # layer spectra of grid median (per band) from per_cell
    spec = {}
    for b, _ in BANDS:
        vals = [per_cell[(ei, ki)][b]
                for ei in range(13) for ki in (1, 2, 3)]
        spec[b] = float(np.median(vals))
    log(f'grid cos band medians: {spec}')

    # entity-side anchor (constructive; descriptive only)
    e_side = []
    for ei, (dom, cls, ent) in enumerate(ent_map):
        ax = cls_axis[cls]
        cl = cos_layer(m_e[:, ei, :], ax)
        e_side.append(float(np.median([cl[i] for i in BANDS[2][1]])))
    e_med = float(np.median(e_side))
    log(f'e main vs own class axis (CONSTRUCTIVE anchor): {e_med:.4f}')

    # nulls
    rng = np.random.default_rng(SEED)
    log(f'axis-perm null: {N_PERM} perms on 39 cells...')
    n1 = axis_perm_null(int_ek, ent_map, cls_axis, dom_axis, rng)
    q999 = float(np.quantile(n1, 0.999))
    n2 = rand_dir_null()
    log(f'N1 q999={q999:.4f} (obs S_grid={s_grid:.4f})  '
        f'N2 rand median={float(np.median(n2)):.4f}')
    g_null = bool(s_grid > q999)

    g_ek = bool(s_ek >= AXIS_GATE)
    verdict = 'EK_%s_%s' % (
        'BINDING_ALIGNED' if g_ek else 'DIVERGENCE_EXT',
        'SIG' if g_null else 'UNSTABLE')
    log(f'VERDICT: {verdict}')

    report_save('report_main.json', dict(
        verdict=verdict,
        anchor=dict(angle_dev=dev, mk_cos=mk_repro, p4284=med84),
        ek=dict(word=word, s_ek=s_ek, s_grid=s_grid, band_spec=spec,
                per_entity_e_side=e_side, e_side_median=e_med),
        null=dict(n1_q999=q999, n2_rand_median=float(np.median(n2)),
                  n1_mean=float(n1.mean())),
        gates=dict(G_EK=g_ek, G_NULL=g_null),
        meta=dict(phase='p4293', seed=SEED, elapsed=time.time() - t0)))
    report_save('layer_spectra.json', dict(
        word_layers={kw: word[kw]['layers'] for kw in word}))
    log('report written')


def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke()
    else:
        try:
            main()
        finally:
            with open(os.path.join(RES, 'main_log.txt'), 'w',
                      encoding='utf-8') as f:
                f.write('\n'.join(log_lines))


if __name__ == '__main__':
    main_cli()
