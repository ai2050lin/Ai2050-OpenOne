# -*- coding: utf-8 -*-
"""P4412 - COLOR_AXIS: colour attribute axis and continuous attribute
dimension (glm line).

PREREG v1 (frozen 2026-12-17 08:53, tests/glm5/p4412_PREREG_v1.md).
Materials (frozen here, deterministic):
  GRID   13 entities x 8 colour words 红/橙/黄/绿/蓝/紫/黑/白,
         f'{e}是{c}的。' = 104 rows (entity block factor, colour 1-char
         -> colour main effect is token-length clean within grid).
  TYP13  typical-colour anchor rows f'{e}是{c}的。' with TYP dict
         (11 concrete entries + 2 abstract metaphor entries 快乐=红/数学=蓝,
         registered as metaphor). Subset of grid rows, used as behavioural
         anchor + injection target selection only.
  COORD  per-entity 4 natural typical-colour sentences (template list
         below) -> entity colour coordinates (descriptive).
  SHAPE  圆的/方的/扁的/尖的 x 13 = 52 rows f'{e}是{sh}。'
  SIZE   大的/小的 x 13 = 26 rows f'{e}是{sz}。'  (PREREG wrote 13x4 for
         both; size has only 2 words -> 13x2, typo registered).
  INJ    f'{e}是一种东西。'/f'{e}是一种事物。' (P4246 anchor frames) x13
         = 26 rows, injection readout rows.

Frozen assets: P4020/P45 entity table (13 first entities, P4284
precedent); P4246 strip_axes cls_axis (13 class axes) for H4; glm engine.

Gates at L39 last column (PREREG v1 §3):
  G-DIM:    colour main-effect energy fraction >=5% AND n90 (SVs to 90%
            cumulative energy) <=4 -> AXIS_LOWDIM; frac <2% OR n90 >6 ->
            FIELD_DIFFUSE; middle zone -> AXIS_MODERATE (gap-fill branch,
            registered: PREREG names two branches only).
  G-ORDER:  per-entity-centred spectrum projections (6 spectrum colours
            红<橙<黄<绿<蓝<紫) onto colour subspace PC1, two-sided
            Spearman |rho| vs |null| q999 (seed 4412) -> ORDER_HIT.
            Instrument note: PC1 sign is SVD-arbitrary (selftest st4
            discovery, registered), so the preregistered "positive
            sign" is descriptive under a deterministic orientation
            convention, not a gate component.
  G-INJECT: typical colour direction @dose1.0 injected at L39 output last
            column -> typical-colour logit margin change significant
            (entity-permutation null, 200 perms) AND >=5x shape/size
            direction controls (norm-matched) -> INJECT_HIT.
  H4:       top-3 colour axes vs 13 frozen class axes: binary trigger =
            any axis-pair |cos| >=0.7 -> COORD_SUBORDINATE, else
            COORD_SEPARATE; med-of-max <0.3 recorded as descriptive
            med_pass flag (gap-fill registered: PREREG two-branch
            decision hinges on the 0.7 trigger). Random-direction null
            (2000 Gaussian dirs) reported as descriptive deviation.
Verdict: COLOR_{AXIS_LOWDIM|FIELD_DIFFUSE|AXIS_MODERATE}_{
  ORDER_HIT|MISS}_{INJECT_HIT|MISS}_{COORD_SEPARATE|SUBORDINATE}.
Honest boundary: 8 colour words = discrete scale, supports "ordering"
claims only (registered).
stages: selftest (CPU) / smoke / main (GPU).
"""
import argparse
import importlib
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

RES = os.path.join(HERE, 'result', 'p4412_color_axis')
os.makedirs(RES, exist_ok=True)
SEED = 4412
LAYERS = P45.LAYERS
L39 = LAYERS - 1
CHUNK = 48
COLORS = ['红', '橙', '黄', '绿', '蓝', '紫', '黑', '白']
SPECTRUM = ['红', '橙', '黄', '绿', '蓝', '紫']
SHAPES = ['圆的', '方的', '扁的', '尖的']
SIZES = ['大的', '小的']
TYP = {'苹果': '红', '牛肉': '红', '白菜': '绿', '玫瑰': '红', '松树': '绿',
       '老虎': '黄', '麻雀': '黑', '鲤鱼': '红', '桌子': '黄', '汽车': '黑',
       '钢琴': '黑', '快乐': '红', '数学': '蓝'}
TYP_METAPHOR = ['快乐', '数学']
COORD_TPL = ['{e}通常是{c}色的。', '{e}看起来是{c}色的。',
             '成熟的{e}是{c}色的。', '典型的{e}是{c}色的。']
ANCHORS = ['东西', '事物']
N_PERM_ORDER = 2000
N_PERM_INJ = 200
N_NULL_RND = 2000
G_DIM_HI, G_DIM_LO = 0.05, 0.02
N90_MAX, N90_MIN = 4, 6
INJ_RATIO = 5.0
H4_MED, H4_MAX = 0.3, 0.7
ANCHOR_TOL = 1e-6

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines():
    with open(os.path.join(RES, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


def entities13():
    return [lst[0] for _d, dd in P45.HIER.items()
            for _c, lst in dd['classes'].items()]


def build_rows():
    ents = entities13()
    rows = []
    for e in ents:
        for c in COLORS:
            rows.append(('grid', e, c, f'{e}是{c}的。'))
    for e in ents:
        rows.append(('typ', e, TYP[e], f'{e}是{TYP[e]}的。'))
    for e in ents:
        for tpl in COORD_TPL:
            rows.append(('coord', e, TYP[e],
                         tpl.format(e=e, c=TYP[e])))
    for e in ents:
        for sh in SHAPES:
            rows.append(('shape', e, sh, f'{e}是{sh}。'))
    for e in ents:
        for sz in SIZES:
            rows.append(('size', e, sz, f'{e}是{sz}。'))
    for e in ents:
        for a in ANCHORS:
            rows.append(('inj', e, a, f'{e}是一种{a}。'))
    n = len(rows)
    assert n == 104 + 13 + 52 + 52 + 26 + 26, n
    return rows


def material_check(tok, rows):
    for *_, s in rows:
        enc = tok.encode(s, add_special_tokens=False)
        assert tok.decode(enc) == s, f'roundtrip fail: {s!r}'


def capture(model, rows, tag, n_layers=None):
    t = model.t
    nl = LAYERS if n_layers is None else n_layers
    n = len(rows)
    hid = model.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((nl, n, hid), dtype=np.float32)
    sents = [r[3] for r in rows]
    done = 0
    t0 = time.time()
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P45.batch_prep(model, seqs)
        assert bool(vb[:, -1].all())
        acc = []
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(nl):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(xb.shape[0], xb.shape[1], -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
                acc.append(xb[:, -1, :].float().cpu().numpy())
        out[:, st:st + len(seqs), :] = np.stack(acc, 0)
        done += len(seqs)
        el = time.time() - t0
        log(f'{tag} capture {done}/{n} elapsed={el:.0f}s '
            f'eta={el / max(done, 1) * (n - done):.0f}s')
    assert np.isfinite(out).all()
    return out


def capture_res_edit(model, rows, delta_row):
    """L39 last-column states with per-row delta added to the residual
    stream at L39 output, last position (injection arm).
    delta_row: (n, W) numpy — one direction per row (batched: 1 forward
    per arm, permutation null affordable)."""
    t = model.t
    n = len(rows)
    hid = model.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((n, hid), dtype=np.float32)
    sents = [r[3] for r in rows]
    dt = None
    if delta_row is not None:
        import torch as _t
        dt = _t.tensor(np.ascontiguousarray(
            delta_row.astype(np.float32)), dtype=_t.float32).cuda()[:, None, :]
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P45.batch_prep(model, seqs)
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(xb.shape[0], xb.shape[1], -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
                    if b == L39 and dt is not None:
                        xb = xb + dt[st:st + len(seqs)]
        out[st:st + len(seqs)] = xb[:, -1, :].float().cpu().numpy()
    assert np.isfinite(out).all()
    return out


def ga0(model, rows):
    s1 = capture(model, rows[:8], 'ga0_r1', n_layers=3)
    s2 = capture(model, rows[:8], 'ga0_r2', n_layers=3)
    dev = float(np.abs(s1 - s2).max())
    assert dev == 0.0, f'G-A0 fail dev={dev}'
    return dev


def anchor_check():
    bundle = M46.load_bundle(M46.RES, 'glm', L39)
    nodes, amap = M52.node_sets(bundle)
    D, C = M52.angle_matrix(nodes, amap)
    Df = np.load(os.path.join(M52.RES, 'angle_D_glm.npy'))
    dev = float(np.abs(D - Df).max())
    if dev > ANCHOR_TOL:
        raise RuntimeError(f'G-ANCHOR FAIL dev={dev:.3e}')
    log(f'G-ANCHOR pass dev={dev:.3e}')
    cls_axis, dom_axis, _ec, _ed, _anc = M46.strip_axes(bundle)
    return cls_axis, dom_axis


# ------------------------------------------------------------------ analysis
def n90_energy(sv):
    e = sv ** 2
    cum = np.cumsum(e) / (e.sum() + 1e-12)
    return int(np.searchsorted(cum, 0.90) + 1)


def part_ratio(sv):
    p = sv ** 2
    p = p / (p.sum() + 1e-12)
    return float(1.0 / ((p ** 2).sum() + 1e-12))


def one_way_main(H, ax_other_mean_axes):
    """H (n_e, n_c, W): colour main effect (n_c, W) = mean over entities
    minus grand mean; energy fraction of total."""
    m = H.mean(axis=(0, 1))
    main_c = H.mean(axis=0) - m                    # (n_c, W)
    main_e = H.mean(axis=1) - m
    tot = float(((H - m) ** 2).sum())
    n_e, n_c, W = H.shape
    e_c = float((main_c ** 2).sum()) * (n_e * n_c / n_c)
    e_e = float((main_e ** 2).sum()) * (n_e * n_c / n_e)
    return main_c, main_e, tot, e_c, e_e


def spearman(x, y):
    return P45.spearman(list(x), list(y))


def order_test(grid_states, rows, ents):
    """Spectrum ordering on per-entity-centred projections.
    INSTRUMENT NOTE (registered, selftest st4 discovery): the subspace
    PC1 sign is arbitrary (SVD sign ambiguity) — a reversed spectrum
    flips v1 too, so the preregistered "positive sign" is not testable
    as written. Falsifiable content = one-axis monotone ordering
    structure, tested two-sided: |rho| vs |null| q999. The signed rho is
    reported descriptively after a deterministic orientation convention
    (v1 flipped so median per-entity rho >= 0); the sign carries no
    evidence either way."""
    gidx = [i for i, r in enumerate(rows) if r[0] == 'grid']
    H = grid_states[gidx]                          # (13*8, W) rows ordered
    H = H.reshape(len(ents), len(COLORS), -1)
    spec_cols = [COLORS.index(c) for c in SPECTRUM]
    D = H[:, spec_cols, :]                         # (13, 6, W)
    Dc = D - D.mean(axis=1, keepdims=True)         # per-entity centre
    flat = Dc.reshape(-1, Dc.shape[-1])
    Mc = Dc.mean(axis=0)                           # (6, W) colour means
    Mc0 = Mc - Mc.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Mc0, full_matrices=False)
    v1 = Vt[0]
    proj = flat @ v1                               # (13*6,)
    ranks = np.tile(np.arange(1, 7), len(ents)).astype(float)
    rho_raw = spearman(proj, ranks)
    # deterministic orientation: flip so median per-entity rho >= 0
    per_ent_raw = [float(spearman(proj[k * 6:(k + 1) * 6],
                                  np.arange(1, 7)))
                   for k in range(len(ents))]
    if float(np.median(per_ent_raw)) < 0:
        proj = -proj
        rho_raw = -rho_raw
        per_ent_raw = [-x for x in per_ent_raw]
    rho = rho_raw
    rng = np.random.default_rng(SEED)
    null = np.array([spearman(proj, rng.permutation(ranks))
                     for _ in range(N_PERM_ORDER)])
    q999_abs = float(np.quantile(np.abs(null), 0.999))
    hit = bool(abs(rho) > q999_abs)
    return dict(rho=rho, rho_abs=abs(rho), q999_abs=q999_abs, hit=hit,
                instrument_note='two-sided |rho| test; PC1 sign '
                                'convention = flip to median per-entity '
                                'rho >= 0 (sign descriptive only)',
                per_entity_rho=[round(x, 4) for x in per_ent_raw],
                median_per_entity=float(np.median(per_ent_raw)),
                v1_energy=float(S[0] ** 2 / (S ** 2).sum() + 1e-12))


def inj_stats(model, rows, grid_states, tok):
    """G-INJECT: colour direction injection vs shape/size controls.
    All arms batched (one forward per arm); permutation null = 200
    batched forwards."""
    gidx = [i for i, r in enumerate(rows) if r[0] == 'grid']
    Hg = grid_states[gidx].reshape(len(entities13()), len(COLORS), -1)
    d_c = Hg.mean(axis=0) - Hg.mean(axis=(0, 1))       # (8, W)
    sidx = [i for i, r in enumerate(rows) if r[0] == 'shape']
    zidx = [i for i, r in enumerate(rows) if r[0] == 'size']
    Hs = grid_states[sidx].reshape(len(entities13()), len(SHAPES), -1)
    Hz = grid_states[zidx].reshape(len(entities13()), len(SIZES), -1)
    d_sh = Hs.mean(axis=0) - Hs.mean(axis=(0, 1))      # (4, W)
    d_sz = Hz.mean(axis=0) - Hz.mean(axis=(0, 1))      # (2, W)

    inj_idx = [i for i, r in enumerate(rows) if r[0] == 'inj']
    inj_rows = [rows[i] for i in inj_idx]
    ents = entities13()

    def color_margins(states):
        # states (26, W) -> logits (26, vocab); colour word first tokens
        cids = []
        for c in COLORS:
            enc = tok.encode(c, add_special_tokens=False)
            assert len(enc) == 1, f'colour {c} not single token: {enc}'
            cids.append(enc[0])
        import torch as _t
        h = _t.tensor(states, dtype=_t.float32).cuda()
        wdt = model.model.lm_head.weight.dtype      # bf16 engine weights
        with _t.no_grad():
            lg = model.logits(h.to(wdt))            # (26, vocab)
        lg = lg[:, cids].float().cpu().numpy()         # (26, 8)
        typ_margin = []
        for k, r in enumerate(inj_rows):
            e = r[1]
            ci = COLORS.index(TYP[e])
            others = [j for j in range(len(COLORS)) if j != ci]
            typ_margin.append(float(lg[k, ci] - lg[k, others].mean()))
        return np.array(typ_margin)

    base_m = color_margins(capture(model, inj_rows, 'inj_base',
                                   n_layers=LAYERS)[L39])
    t0 = time.time()

    def run_arm(vec_per_ent):
        delta = np.stack([vec_per_ent[r[1]] for r in inj_rows], 0)
        return capture_res_edit(model, inj_rows, delta)

    color_vec = {e: d_c[COLORS.index(TYP[e])] for e in ents}
    # norm-matched controls: shape/size direction scaled to ||d_typ||
    def ctrl_vec(dirs):
        out = {}
        for k, e in enumerate(ents):
            v = dirs[k % len(dirs)]
            out[e] = v / (np.linalg.norm(v) + 1e-12) * \
                np.linalg.norm(color_vec[e])
        return out
    shape_vec = ctrl_vec([d_sh[j] for j in range(len(SHAPES))])
    size_vec = ctrl_vec([d_sz[j] for j in range(len(SIZES))])

    arms = {}
    for tag, vec in (('color', color_vec), ('shape', shape_vec),
                     ('size', size_vec)):
        arms[tag] = color_margins(run_arm(vec))
        log(f'inj arm {tag} done ({time.time() - t0:.0f}s)')
    d_color = float((arms['color'] - base_m).mean())
    d_ctrl = float(np.mean(np.concatenate([
        np.abs(arms['shape'] - base_m),
        np.abs(arms['size'] - base_m)])))
    # entity-permutation null for colour direction
    rng = np.random.default_rng(SEED + 1)
    null = []
    for pi in range(N_PERM_INJ):
        perm = rng.permutation(len(ents))
        vp = {ents[i]: color_vec[ents[perm[i]]] for i in range(len(ents))}
        m = color_margins(run_arm(vp))
        null.append(float((m - base_m).mean()))
        if (pi + 1) % 50 == 0:
            log(f'inj perm {pi + 1}/{N_PERM_INJ} ({time.time() - t0:.0f}s)')
    null = np.array(null)
    p_val = float((np.sum(np.abs(null) >= abs(d_color)) + 1)
                  / (N_PERM_INJ + 1))
    ratio = abs(d_color) / (abs(d_ctrl) + 1e-9)
    hit = bool(p_val < 0.01 and ratio >= INJ_RATIO)
    log(f'G-INJECT d_color={d_color:.3f} ctrl={d_ctrl:.3f} '
        f'ratio={ratio:.1f} p={p_val:.4f} hit={hit}')
    return dict(d_color=d_color, d_ctrl=d_ctrl, ratio=ratio, p=p_val,
                hit=hit, null_med=float(np.median(np.abs(null))))


def h4_check(grid_states, rows, cls_axis):
    """H4: colour axes vs 13 class axes cos geometry."""
    gidx = [i for i, r in enumerate(rows) if r[0] == 'grid']
    H = grid_states[gidx].reshape(len(entities13()), len(COLORS), -1)
    Mc = H.mean(axis=0)                                 # (8, W)
    Mc0 = Mc - Mc.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Mc0, full_matrices=False)
    axes = Vt[:3]                                       # (3, W)
    cls = np.stack([cls_axis[c] for c in cls_axis], 0)
    cls = cls / (np.linalg.norm(cls, axis=1, keepdims=True) + 1e-12)
    ax_n = axes / (np.linalg.norm(axes, axis=1, keepdims=True) + 1e-12)
    C = np.abs(ax_n @ cls.T)                            # (3, 13)
    per_max = C.max(axis=1)
    med = float(np.median(per_max))
    mx = float(C.max())
    # random-direction null for median-of-max statistic
    rng = np.random.default_rng(SEED + 2)
    W = axes.shape[1]
    null_med = []
    for _ in range(N_NULL_RND):
        v = rng.normal(size=W)
        v /= np.linalg.norm(v)
        null_med.append(float(np.abs(cls @ v).max()))
    null_med = np.array(null_med)
    label, med_pass = h4_label(med, mx)
    return dict(cos_matrix=[[round(float(x), 4) for x in row] for row in C],
                 per_axis_max=[round(float(x), 4) for x in per_max],
                 median_max=med, global_max=mx, med_pass=med_pass,
                 null_q95=float(np.quantile(null_med, 0.95)),
                 null_median=float(np.median(null_med)), label=label,
                 cls_names=list(cls_axis.keys()))


def h4_label(med, mx):
    """PREREG H4: single-axis cos >0.7 -> SUBORDINATE (binary trigger);
    med<0.3 recorded as the SEPARATE description criterion (med_pass).
    Gap-fill registered: the two PREREG branches are decided by the 0.7
    trigger alone; med is descriptive."""
    label = 'COORD_SUBORDINATE' if mx >= H4_MAX else 'COORD_SEPARATE'
    return label, bool(med < H4_MED)


def verdict_name(g_dim, g_order, g_inj, h4):
    return (f'COLOR_{g_dim}_{g_order}_{g_inj}_{h4}')


# ------------------------------------------------------------------ stages
def smoke():
    import torch as _t
    rows = build_rows()
    log(f'smoke: {len(rows)} rows defined')
    cls_axis, dom_axis = anchor_check()
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    material_check(m.tok, rows)
    log('material OK')
    s1 = capture(m, rows[:8], 'smoke_r1', n_layers=3)
    s2 = capture(m, rows[:8], 'smoke_r2', n_layers=3)
    dev = float(np.abs(s1 - s2).max())
    assert dev == 0.0, f'smoke bit-dev fail {dev}'
    log(f'smoke bit-repeat dev={dev} OK')
    lens = [len(m.tok.encode(r[3], add_special_tokens=False)) for r in rows]
    log(f'token lens min={min(lens)} max={max(lens)}')
    # colour words single token check (readout precondition)
    for c in COLORS:
        enc = m.tok.encode(c, add_special_tokens=False)
        assert len(enc) == 1, f'colour {c} multi-token {enc}'
    log('colour tokens OK')
    del m
    _t.cuda.empty_cache()
    log('smoke PASS')


def main():
    import torch as _t
    t0 = time.time()
    rows = build_rows()
    cls_axis, dom_axis = anchor_check()
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    material_check(m.tok, rows)
    log('material OK')
    dev0 = ga0(m, rows)
    log(f'G-A0 dev={dev0}')
    lens = [len(m.tok.encode(r[3], add_special_tokens=False)) for r in rows]
    states = capture(m, rows, 'glm')
    np.savez_compressed(os.path.join(RES, 'states_glm.npz'),
                        states=states)
    log(f'states saved {states.shape} ({time.time() - t0:.0f}s)')

    gidx = [i for i, r in enumerate(rows) if r[0] == 'grid']
    H = states[L39][gidx].reshape(len(entities13()), len(COLORS), -1)
    main_c, main_e, tot, e_c, e_e = one_way_main(H, None)
    frac_c = e_c / (tot + 1e-12)
    U, S, Vt = np.linalg.svd(main_c, full_matrices=False)
    n90 = n90_energy(S)
    pr = part_ratio(S)
    g_dim = ('AXIS_LOWDIM' if frac_c >= G_DIM_HI and n90 <= N90_MAX
             else 'FIELD_DIFFUSE' if frac_c < G_DIM_LO or n90 > N90_MIN
             else 'AXIS_MODERATE')
    log(f'G-DIM frac={frac_c:.4f} n90={n90} PR={pr:.2f} -> {g_dim}')

    order = order_test(states[L39], rows, entities13())
    g_order = 'ORDER_HIT' if order['hit'] else 'MISS'
    log(f'G-ORDER |rho|={order["rho_abs"]:.4f} '
        f'q999abs={order["q999_abs"]:.4f} -> {g_order}')

    inj = inj_stats(m, rows, states[L39], m.tok)
    g_inj = 'INJECT_HIT' if inj['hit'] else 'MISS'
    h4 = h4_check(states[L39], rows, cls_axis)
    log(f'H4 median_max={h4["median_max"]:.3f} global_max='
        f'{h4["global_max"]:.3f} -> {h4["label"]}')

    verdict = verdict_name(g_dim, g_order, g_inj, h4['label'])
    log(f'VERDICT {verdict}')

    # per-sentence raw values
    per = []
    for i, r in enumerate(rows):
        per.append(dict(kind=r[0], ent=r[1], word=r[2], sent=r[3],
                        tok_len=int(lens[i]),
                        margin39_l2=round(float(np.linalg.norm(
                            states[L39, i])), 2)))
    rep = dict(
        verdict=verdict,
        gates=dict(
            G_DIM=dict(label=g_dim, frac_color=frac_c, frac_entity=e_e
                       / (tot + 1e-12), n90=n90, part_ratio=pr,
                       gate=f'>={G_DIM_HI}&n90<={N90_MAX} LOWDIM/'
                            f'<{G_DIM_LO}|n90>{N90_MIN} DIFFUSE'),
            G_ORDER=dict(label=g_order, **{k: v for k, v in order.items()}),
            G_INJECT=dict(label=g_inj, **inj),
            H4=dict(label=h4['label'], median_max=h4['median_max'],
                    global_max=h4['global_max'], null_q95=h4['null_q95'],
                    cos_matrix=h4['cos_matrix'],
                    per_axis_max=h4['per_axis_max'],
                    cls_names=h4['cls_names'])),
        anchors=dict(g_anchor_dev=0.0, ga0_dev=dev0),
        typ_metaphor_registered=TYP_METAPHOR,
        size_grid_note='PREREG wrote 13x4 for size grid; size has 2 words '
                       '-> 13x2 (typo registered, verdict unaffected)',
        per_sentence=per,
        meta=dict(phase='p4412', seed=SEED, n_rows=len(rows),
                  colors=COLORS, spectrum=SPECTRUM, shapes=SHAPES,
                  sizes=SIZES, typ=TYP,
                  n_perm_order=N_PERM_ORDER, n_perm_inj=N_PERM_INJ,
                  elapsed=time.time() - t0))
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    save_lines()
    log(f'elapsed={(time.time() - t0) / 60:.1f}min')
    return rep


# ------------------------------------------------------------------ selftest
def selftest():
    rng = np.random.default_rng(11)
    # st1: n90 / part_ratio on known spectra
    sv = np.array([10.0, 1.0, 1.0, 0.1, 0.1, 0.1])
    assert n90_energy(sv) == 1, n90_energy(sv)
    sv2 = np.array([1.0] * 8)
    assert n90_energy(sv2) == 8
    assert abs(part_ratio(sv2) - 8.0) < 1e-9
    log('st1 n90/PR OK')

    # st2: one-way conservation on random synthetic (full-table identity:
    # inter = H - row_mean - col_mean + grand = H - me - mc - m)
    W = 32
    H = rng.normal(size=(13, 8, W)).astype(np.float64)
    mc, me, tot, ec, ee = one_way_main(H, None)
    m = H.mean(axis=(0, 1))
    inter = H - me[:, None, :] - mc[None, :, :] - m[None, None, :]
    e_i = float((inter ** 2).sum())
    assert abs(ec + ee + e_i - tot) / tot < 1e-9, \
        f'conservation fail {ec + ee + e_i} vs {tot}'
    log('st2 one-way conservation OK')

    # st3: exactly colour-additive synthetic -> frac_c ~ dominant
    eff_c = rng.normal(size=(8, W))
    Heff = np.zeros((13, 8, W))
    for e in range(13):
        for c in range(8):
            Heff[e, c] = eff_c[c]
    _, _, tot3, ec3, _ = one_way_main(Heff, None)
    assert ec3 / tot3 > 0.99, ec3 / tot3
    log('st3 additive colour dominant OK')

    # st4: order_test both branches on synthetic
    rows = build_rows()
    ents = entities13()
    W2 = 16
    # construct spectrum-aligned grid states: colour effect increases
    # linearly along one direction
    v = rng.normal(size=W2)
    states = np.zeros((len(rows), W2), np.float32)
    gi = [i for i, r in enumerate(rows) if r[0] == 'grid']
    for k, i in enumerate(gi):
        states[i] = 10.0 * (k % 8 + 1) * v
    res = order_test(states, rows, ents)
    assert abs(res['rho']) > 0.99 and res['hit'], res
    # reversed spectrum: |rho| still ~1 (PC1 sign flips too — instrument
    # note); noise case: no ordering, MISS
    states2 = states.copy()
    for k, i in enumerate(gi):
        states2[i] = 10.0 * (8 - k % 8) * v
    res2 = order_test(states2, rows, ents)
    assert abs(res2['rho']) > 0.99 and res2['hit'], res2
    rngn = np.random.default_rng(5)
    states3 = states.copy()
    for k, i in enumerate(gi):
        states3[i] = rngn.normal(size=states.shape[1]) * 10.0
    res3 = order_test(states3, rows, ents)
    assert not res3['hit'], res3
    log(f'st4 order branches OK (mono |rho|={abs(res["rho"]):.3f} hit; '
        f'reversed |rho|={abs(res2["rho"]):.3f} hit; noise hit='
        f'{res3["hit"]})')

    # st5: H4 label logic (unit) + subordinate end-to-end synthetic
    lab, mp = h4_label(0.1, 0.5)
    assert lab == 'COORD_SEPARATE' and mp
    lab2, mp2 = h4_label(0.5, 0.85)
    assert lab2 == 'COORD_SUBORDINATE' and not mp2
    cls = {'c1': v.copy(), 'c2': rng.normal(size=W2)}
    # colour PC1 aligns with v -> max cos ~1 -> subordinate to c1
    res3 = h4_check(states, rows, cls)
    assert res3['label'] == 'COORD_SUBORDINATE', res3['label']
    log('st5 H4 label + subordinate synthetic OK')

    # st6: injection hit branch logic on synthetic margins
    def inj_hit(d_color, d_ctrl, p):
        ratio = abs(d_color) / (abs(d_ctrl) + 1e-9)
        return bool(p < 0.01 and ratio >= INJ_RATIO)
    assert inj_hit(0.5, 0.05, 0.001) is True      # ratio 10x, significant
    assert inj_hit(0.5, 0.2, 0.001) is False      # ratio 2.5x < 5
    assert inj_hit(0.5, 0.05, 0.5) is False       # not significant
    assert inj_hit(0.0, 0.05, 0.001) is False     # zero effect
    log('st6 inj branch logic OK')

    # st7: verdict naming all branches
    import re
    pat = re.compile(r'^COLOR_(AXIS_LOWDIM|FIELD_DIFFUSE|AXIS_MODERATE)_'
                     r'(ORDER_HIT|MISS)_(INJECT_HIT|MISS)_'
                     r'(COORD_SEPARATE|COORD_SUBORDINATE)$')
    for gd in ('AXIS_LOWDIM', 'FIELD_DIFFUSE', 'AXIS_MODERATE'):
        for go in ('ORDER_HIT', 'MISS'):
            for gj in ('INJECT_HIT', 'MISS'):
                for gh in ('COORD_SEPARATE', 'COORD_SUBORDINATE'):
                    s = verdict_name(gd, go, gj, gh)
                    assert pat.match(s), s
    log('st7 verdict naming OK')

    # st8: rows structure
    rows2 = build_rows()
    kinds = {}
    for r in rows2:
        kinds[r[0]] = kinds.get(r[0], 0) + 1
    assert kinds == dict(grid=104, typ=13, coord=52, shape=52, size=26,
                         inj=26), kinds
    log('st8 rows OK')
    log('selftest ALL PASS')
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    a = ap.parse_args()
    dict(selftest=selftest, smoke=smoke, main=main)[a.stage]()
