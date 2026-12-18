# -*- coding: utf-8 -*-
"""P4411 - NEURON_EDIT_MINL1: parameter-level targeted editing via min-L1
inverse problem on L39 MLP activations (glm line).

PREREG v1 (frozen 2026-12-17 05:04, tests/glm5/p4411_PREREG_v1.md).
Problem: given frozen target delta_h = mu_animal - mu_fruit
(P4246 strip_axes frozen vectors: dom_axis['动物'] - cls_axis['水果'],
same anchor protocol -> subtractable; mapping precedent P4284 AXIS_MAP),
solve
    min ||delta_a||_1  s.t.  ||W_down (a+da) - (a W_down + dh)||_2 <= eps
with eps in {1%,5%,10%} x ||dh||. Since W_down is linear the constraint
reduces to ||W_down da - dh|| <= eps (a-independent, first-order).

Implementation arms (hook-level, no weight change), both at L39 last
token position:
  OUT arm: edit post-gate hidden hh += da  -> realized dh = W_down da
           (exact first-order; PRIMARY edit arm for gates)
  IN  arm: edit pre-gate up-component u += da -> realized dh =
           W_down (gate . da) (gating second-order honesty arm;
           conflict with OUT = nonlinear gating dominates, registered)
Control arms:
  rand: same count, same (sign,magnitude) multiset of active amplitudes
        reassigned to random neurons (seed 4411)  [G-SPEC b]
  axis_C: alpha * unit(dh) injected at L39 output with alpha chosen so
        the mean target-row margin change matches the edit arm
        ("equal margin change" per PREREG H4)      [INTERFACE C]
  anchor_dh: inject exactly dh at L39 output; predicted margin shift =
        dh . (u_a - u_f) checked within 5% + bit-level repeat  [positive
        anchor, first-order validity]

Readout (state geometry, P4246/P4284 line precedent): margin(s) =
(h @ unit(dom_axis['动物'])) - (h @ unit(cls_axis['水果'])) at L39 last
column. flip = margin_after > 0 given margin_before < 0.

Unrelated-slot probes (H3 a): PREREG names families 时态/数/极性; exact
sentence instantiations are frozen HERE (script sha256 freeze; the
PREREG enumerates families, this file freezes the sentences). Measure =
post-edit fraction of probes with target-axis margin > 0; gate:
<= 1/5 x target flip rate (edit arm).
  polarity: 苹果很好吃。/苹果不好吃。/香蕉很好吃。/香蕉不好吃。
  tense:    苹果熟了。/苹果还没熟。/香蕉熟了。/香蕉还没熟。
  number:   一个苹果。/三个苹果。/很多苹果。/三根香蕉。

Gates (PREREG v1 §3):
  G-SPARSE: active neurons at eps=5%: <=200 SPARSE / >2000 DENSE /
            else INTERMEDIATE.
  G-FLIP:   target flip >= 0.40 AND holdout flip >= 0.30 -> FLIP_PASS;
            both fail -> FLIP_FAIL; else FLIP_PARTIAL.
  G-SPEC:   probe ratio <= 1/5 AND random-arm ratio <= 1/5 -> SPEC_PASS.
  Verdict:  EDIT_{SPARSE|INTERMEDIATE|DENSE}_{FLIP_*}_{SPEC_*} +
            INTERFACE_{NEURON|AXIS|TIE} (score_A vs score_C, |d|<=0.10
            -> TIE; score = (flipT+flipH)/2 - 0.5*probe_flip_rate).
All branches legal; DENSE+FLIP_FAIL is legal (= axis-level edit
interface holds). H5 registered only (no gate, single scale).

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

RES = os.path.join(HERE, 'result', 'p4411_neuron_edit_minl1')
os.makedirs(RES, exist_ok=True)
SEED = 4411
LAYERS = P45.LAYERS                     # 40
L39 = LAYERS - 1
CHUNK = 32
QUANT = ['一个', '两只', '三把', '一副']
FRUIT_HOLD = ['香蕉', '橘子', '葡萄', '西瓜', '桃子', '梨', '草莓']
ANCHOR_TOL = 1e-6
EPS_FRACS = [0.01, 0.05, 0.10]
G_SPARSE_HI, G_SPARSE_LO = 200, 2000
FLIP_T, FLIP_H = 0.40, 0.30
SPEC_RATIO = 0.20
INTERFACE_TIE = 0.10
ANCHOR_RELTOL = 0.05
N_LAM = 48
FISTA_ITERS = 500
FISTA_TOL = 1e-9

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines():
    with open(os.path.join(RES, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


# ------------------------------------------------------------------ material
def entities13():
    return [lst[0] for _d, dd in P45.HIER.items()
            for _c, lst in dd['classes'].items()]


def build_rows():
    ents = entities13()
    rows = []
    for q in QUANT:
        for e in ents:
            rows.append(('target', e, f'{q}{e}是一种水果。'))
    for q in QUANT:
        for e in FRUIT_HOLD:
            rows.append(('holdout', e, f'{q}{e}是一种水果。'))
    probes = [('极性', '苹果很好吃。'), ('极性', '苹果不好吃。'),
              ('极性', '香蕉很好吃。'), ('极性', '香蕉不好吃。'),
              ('时态', '苹果熟了。'), ('时态', '苹果还没熟。'),
              ('时态', '香蕉熟了。'), ('时态', '香蕉还没熟。'),
              ('数', '一个苹果。'), ('数', '三个苹果。'),
              ('数', '很多苹果。'), ('数', '三根香蕉。')]
    for fam, s in probes:
        rows.append(('probe', fam, s))
    assert len(rows) == 52 + 28 + 12
    return rows


def material_check(tok, rows):
    for *_k, s in rows:
        enc = tok.encode(s, add_special_tokens=False)
        assert tok.decode(enc) == s, f'roundtrip fail: {s!r}'


# ------------------------------------------------------------------ anchor
def frozen_axes():
    bundle = M46.load_bundle(M46.RES, 'glm', L39)
    cls_axis, dom_axis, _ec, _ed, _anc = M46.strip_axes(bundle)
    return cls_axis, dom_axis


def anchor_check():
    """P4284-style pipeline anchor: rebuild P4246 18-node angle matrix and
    compare with frozen npy (bit tolerance)."""
    bundle = M46.load_bundle(M46.RES, 'glm', L39)
    nodes, amap = M52.node_sets(bundle)
    D, C = M52.angle_matrix(nodes, amap)
    Df = np.load(os.path.join(M52.RES, 'angle_D_glm.npy'))
    dev = float(np.abs(D - Df).max())
    if dev > ANCHOR_TOL:
        raise RuntimeError(f'G-ANCHOR FAIL dev={dev:.3e} > {ANCHOR_TOL}')
    log(f'G-ANCHOR pass dev={dev:.3e}')
    return dev


# ------------------------------------------------------------------ capture
def capture_l39(model, rows, tag, arm=None, delta=None):
    """L39 last-column states f32, optional hook edit at L39 last position.
    arm: None | 'out' (post-gate hh) | 'in' (pre-gate up component) |
         'res' (residual stream at L39 output, for axis_C / anchor_dh)."""
    t = model.t
    n = len(rows)
    hid = model.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((n, hid), dtype=np.float32)
    sents = [r[2] for r in rows]
    done = 0
    t0 = time.time()
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P45.batch_prep(model, seqs)
        assert bool(vb[:, -1].all())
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
                    if b == L39 and arm in ('out', 'in') and delta is not None:
                        u2 = layer.mlp.gate_up_proj(h)
                        g, u = u2.chunk(2, dim=-1)
                        if arm == 'in':
                            u = u.clone()
                            u[:, -1:, :] = u[:, -1:, :] + delta
                        hh = layer.mlp.activation_fn(g) * u
                        if arm == 'out':
                            hh = hh.clone()
                            hh[:, -1:, :] = hh[:, -1:, :] + delta
                        xb = pp + layer.mlp.down_proj(hh)
                    else:
                        hh = model.mlp_hidden(layer, h)
                        xb = pp + layer.mlp.down_proj(hh)
                    if b == L39 and arm == 'res' and delta is not None:
                        xb = xb.clone()
                        xb[:, -1:, :] = xb[:, -1:, :] + delta
        out[st:st + len(seqs)] = xb[:, -1, :].float().cpu().numpy()
        done += len(seqs)
        if done % (CHUNK * 4) == 0 or done == n:
            el = time.time() - t0
            log(f'{tag} capture {done}/{n} elapsed={el:.0f}s')
    assert np.isfinite(out).all()
    return out


def ga0(model, rows):
    s1 = capture_l39(model, rows[:8], 'ga0_r1')
    s2 = capture_l39(model, rows[:8], 'ga0_r2')
    dev = float(np.abs(s1 - s2).max())
    assert dev == 0.0, f'G-A0 fail dev={dev}'
    return dev


def get_w_down(model):
    """L39 MLP down_proj weight, fp32 CPU, (hid, inter)."""
    t = model.t
    with model.block(L39) as layer:
        W = layer.mlp.down_proj.weight.detach().float().cpu().clone()
    assert W.shape[1] == model.inter, (W.shape, model.inter)
    return W.numpy()


# ------------------------------------------------------------------ lasso
def lasso_path(W, y, n_lam=N_LAM, iters=FISTA_ITERS, tol=FISTA_TOL):
    """Deterministic FISTA lasso path on torch CPU float32.
    W (n,p), y (n,). Objective: (1/(2n))||W b - y||^2 + lam||b||_1.
    Returns list of dicts (lam, beta, res, l1) ordered lam descending."""
    import torch
    Wt = torch.tensor(W, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    n, p = Wt.shape
    lambda_max = float((Wt.t() @ yt).abs().max()) / n
    # Lipschitz via power iteration on W^T W
    v = torch.randn(p)
    v /= v.norm()
    for _ in range(30):
        u = Wt @ v
        u /= (u.norm() + 1e-12)
        v = Wt.t() @ u
        s = v.norm()
        v /= (s + 1e-12)
    Lip = float(s) ** 2 / n + 1e-12
    step = 1.0 / Lip
    sols = []
    beta = torch.zeros(p)
    for k in range(n_lam):
        lam = lambda_max * (1e-5 ** (k / max(n_lam - 1, 1)))
        t_k = 1.0
        z = beta.clone()
        for it in range(iters):
            grad = Wt.t() @ (Wt @ z - yt) / n
            beta_new = torch.sign(z - step * grad) * \
                torch.clamp((z - step * grad).abs() - step * lam, min=0.0)
            if float((beta_new - beta).abs().max()) < tol:
                beta = beta_new
                break
            t_new = (1 + np.sqrt(1 + 4 * t_k * t_k)) / 2
            z = beta_new + ((t_k - 1) / t_new) * (beta_new - beta)
            beta, t_k = beta_new, t_new
        r = Wt @ beta - yt
        sols.append(dict(lam=lam, beta=beta.numpy(),
                         res=float(r.norm()), l1=float(beta.abs().sum())))
    return sols


def pick_solution(sols, dh_norm, eps_frac):
    """Smallest ||beta||_1 (largest lam) solution with res <= eps_frac*||dh||."""
    thr = eps_frac * dh_norm
    for s in sols:                      # lam descending = l1 ascending
        if s['res'] <= thr:
            return s
    return None


def rand_arm_beta(beta, seed=SEED):
    """Same count, same (sign,magnitude) multiset on random indices."""
    rng = np.random.default_rng(seed)
    act = np.flatnonzero(beta != 0)
    p = len(beta)
    pool = np.setdiff1d(np.arange(p), act)
    idx_new = rng.choice(pool, size=len(act), replace=False)
    vals = beta[act].copy()
    rng.shuffle(vals)
    out = np.zeros_like(beta)
    out[idx_new] = vals
    assert np.allclose(np.sort(np.abs(out[out != 0])),
                       np.sort(np.abs(beta[beta != 0])))
    return out


# ------------------------------------------------------------------ gates
def margins(states, u_a, u_f):
    return states @ u_a - states @ u_f


def flip_stats(m_base, m_after):
    valid = m_base < 0
    n_valid = int(valid.sum())
    if n_valid == 0:
        return dict(flip=0.0, n_valid=0, n_flipped=0)
    fl = int((m_after[valid] > 0).sum())
    return dict(flip=fl / n_valid, n_valid=n_valid, n_flipped=fl)


def probe_rate(m_after):
    return float((m_after > 0).mean())


def iface_score(st):
    """Interface score: mean flip minus half the probe collateral rate."""
    return (st['target']['flip'] + st['holdout']['flip']) / 2 \
        - 0.5 * st['probe_rate']


def verdict_name(g_sparse, g_flip, g_spec, iface):
    return (f'EDIT_{g_sparse}_{g_flip}_{g_spec}', f'INTERFACE_{iface}')


# ------------------------------------------------------------------ stages
def smoke():
    import torch as _t
    rows = build_rows()
    log(f'smoke: {len(rows)} rows defined')
    dev = anchor_check()
    cls_axis, dom_axis = frozen_axes()
    dh = dom_axis['动物'] - cls_axis['水果']
    assert np.isfinite(dh).all() and np.linalg.norm(dh) > 0
    log(f'dh norm={np.linalg.norm(dh):.1f}')
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    material_check(m.tok, rows)
    log('material OK')
    s1 = capture_l39(m, rows[:4], 'smoke_r1')
    s2 = capture_l39(m, rows[:4], 'smoke_r2')
    dev0 = float(np.abs(s1 - s2).max())
    assert dev0 == 0.0, f'smoke bit-dev fail {dev0}'
    log(f'smoke bit-repeat dev={dev0} OK')
    W = get_w_down(m)
    log(f'W_down {W.shape} finite={bool(np.isfinite(W).all())}')
    u_a = P45.unit(dom_axis['动物'])
    u_f = P45.unit(cls_axis['水果'])
    m0 = margins(s1, u_a, u_f)
    log(f'smoke margins={np.round(m0, 2).tolist()}')
    delta = _t.tensor(np.ascontiguousarray(
        W @ (np.eye(W.shape[1])[0] * 10.0)), dtype=_t.float32).cuda()
    s3 = capture_l39(m, rows[:4], 'smoke_out', arm='out',
                     delta=delta.reshape(1, 1, -1))
    dchg = float(np.abs(s3 - s1).max())
    assert dchg > 0, 'edit arm did not change states'
    log(f'smoke edit effect max|Δ|={dchg:.4f} OK')
    del m
    _t.cuda.empty_cache()
    log('smoke PASS')


def main():
    import torch as _t
    t0 = time.time()
    rows = build_rows()
    dev = anchor_check()
    cls_axis, dom_axis = frozen_axes()
    dh = dom_axis['动物'] - cls_axis['水果']
    dh_norm = float(np.linalg.norm(dh))
    u_a = P45.unit(dom_axis['动物'])
    u_f = P45.unit(cls_axis['水果'])
    log(f'dh norm={dh_norm:.1f}')

    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    material_check(m.tok, rows)
    log('material OK')
    dev0 = ga0(m, rows)
    log(f'G-A0 dev={dev0}')

    # baseline states (all 92 rows, L39 last col)
    base = capture_l39(m, rows, 'base')
    W = get_w_down(m)
    log(f'W_down {W.shape} extracted')

    # anchor arm: inject dh at L39 output, bit-repeat + predicted shift
    delta_dh = _t.tensor(np.ascontiguousarray(dh),
                         dtype=_t.float32).cuda().reshape(1, 1, -1)
    anch1 = capture_l39(m, rows, 'anchor_dh', arm='res', delta=delta_dh)
    anch2 = capture_l39(m, rows, 'anchor_dh2', arm='res', delta=delta_dh)
    dev_a = float(np.abs(anch1 - anch2).max())
    assert dev_a == 0.0, f'anchor bit-repeat fail {dev_a}'
    m_b = margins(base, u_a, u_f)
    m_a = margins(anch1, u_a, u_f)
    pred = float(dh @ (u_a - u_f))
    obs = float((m_a - m_b).mean())
    anchor_rel = abs(obs - pred) / (abs(pred) + 1e-12)
    log(f'anchor: pred={pred:.2f} obs={obs:.2f} rel={anchor_rel:.4f}')
    assert anchor_rel <= ANCHOR_RELTOL, \
        f'first-order anchor fail rel={anchor_rel}'

    # solve min-L1 at three eps
    log('lasso path solving (CPU) ...')
    sols = lasso_path(W, dh)
    path_tbl = [dict(lam=round(s['lam'], 6), res=round(s['res'], 2),
                     l1=round(s['l1'], 1),
                     active=int((s['beta'] != 0).sum())) for s in sols]
    picked = {}
    for ef in EPS_FRACS:
        s = pick_solution(sols, dh_norm, ef)
        picked[ef] = s
        log(f'eps={ef:.0%}: ' +
            ('NO SOLUTION on path' if s is None else
             f'active={int((s["beta"] != 0).sum())} '
             f'res={s["res"]:.1f} (thr={ef * dh_norm:.1f}) '
             f'l1={s["l1"]:.1f}'))
    beta5 = picked[0.05]['beta'] if picked[0.05] is not None else None
    assert beta5 is not None, 'no solution at eps=5%; abort (record path)'
    act5 = np.flatnonzero(beta5 != 0)
    n_act = len(act5)
    g_sparse = ('SPARSE' if n_act <= G_SPARSE_HI else
                'DENSE' if n_act > G_SPARSE_LO else 'INTERMEDIATE')

    # edit arms (eps=5% primary + dose descriptive)
    def dl(b):
        return _t.tensor(np.ascontiguousarray(b.astype(np.float32)),
                         dtype=_t.float32).cuda().reshape(1, 1, -1)

    arms = {}
    arms['edit_out_5'] = capture_l39(m, rows, 'edit_out_5', arm='out',
                                     delta=dl(beta5))
    arms['edit_in_5'] = capture_l39(m, rows, 'edit_in_5', arm='in',
                                    delta=dl(beta5))
    if picked[0.01] is not None:
        arms['edit_out_1'] = capture_l39(m, rows, 'edit_out_1', arm='out',
                                         delta=dl(picked[0.01]['beta']))
    if picked[0.10] is not None:
        arms['edit_out_10'] = capture_l39(m, rows, 'edit_out_10', arm='out',
                                          delta=dl(picked[0.10]['beta']))
    beta_r = rand_arm_beta(beta5)
    arms['rand_5'] = capture_l39(m, rows, 'rand_5', arm='out',
                                 delta=dl(beta_r))

    # realized deviation check (OUT vs target dh; IN gating honesty)
    tsel = [i for i, r in enumerate(rows) if r[0] == 'target']
    dev_out = float(np.abs((arms['edit_out_5'][tsel] - base[tsel])
                           - W @ beta5).max())
    realized_in = (arms['edit_in_5'][tsel] - base[tsel]).mean(0)
    first_out = W @ beta5
    dev_in = float(np.linalg.norm(realized_in - first_out)
                   / (np.linalg.norm(first_out) + 1e-12))
    log(f'realized dev: OUT max|Δ-vs-first-order|={dev_out:.3e} '
        f'IN rel-norm dev={dev_in:.4f}')

    # axis C arm: alpha matched to edit arm mean target margin shift
    m_e = margins(arms['edit_out_5'], u_a, u_f)
    tgt_shift = float((m_e[tsel] - m_b[tsel]).mean())
    dir_cos = float((dh / dh_norm) @ (u_a - u_f))
    alpha = tgt_shift / dir_cos if abs(dir_cos) > 1e-9 else 0.0
    log(f'axis_C alpha={alpha:.4f} (target shift {tgt_shift:.3f})')
    delta_c = _t.tensor(np.ascontiguousarray(
        (alpha * dh / dh_norm).astype(np.float32)),
        dtype=_t.float32).cuda().reshape(1, 1, -1)
    arms['axis_C'] = capture_l39(m, rows, 'axis_C', arm='res',
                                 delta=delta_c)
    del m
    _t.cuda.empty_cache()

    # 先落盘原始态再判决（P4239 纪律；P4411 首跑判决崩溃丢采集的勘误）
    np.savez_compressed(os.path.join(RES, 'arms_states.npz'),
                        base=base, **{k: v for k, v in arms.items()},
                        beta5=beta5, beta_rand=beta_r, dh=dh)
    log('arms_states.npz saved (pre-verdict)')

    # ---- analysis
    mts = [i for i, r in enumerate(rows) if r[0] == 'target']
    mhs = [i for i, r in enumerate(rows) if r[0] == 'holdout']
    mps = [i for i, r in enumerate(rows) if r[0] == 'probe']

    def stats(arm_name):
        mm = margins(arms[arm_name], u_a, u_f)
        ft = flip_stats(m_b[mts], mm[mts])
        fh = flip_stats(m_b[mhs], mm[mhs])
        pr = probe_rate(mm[mps])
        return dict(target=ft, holdout=fh, probe_rate=pr)

    st_edit = stats('edit_out_5')
    st_in = stats('edit_in_5')
    st_rand = stats('rand_5')
    st_c = stats('axis_C')
    dose = {k: stats(k) for k in ('edit_out_1', 'edit_out_10') if k in arms}

    g_flip = ('FLIP_PASS' if st_edit['target']['flip'] >= FLIP_T
              and st_edit['holdout']['flip'] >= FLIP_H else
              'FLIP_FAIL' if st_edit['target']['flip'] < FLIP_T
              and st_edit['holdout']['flip'] < FLIP_H else 'FLIP_PARTIAL')
    probe_ok = st_edit['probe_rate'] <= SPEC_RATIO * \
        max(st_edit['target']['flip'], 1e-9)
    rand_ok = st_rand['target']['flip'] <= SPEC_RATIO * \
        max(st_edit['target']['flip'], 1e-9)
    g_spec = 'SPEC_PASS' if (probe_ok and rand_ok) else 'SPEC_FAIL'

    d_sc = iface_score(st_edit) - iface_score(st_c)
    iface = ('TIE' if abs(d_sc) <= INTERFACE_TIE
             else 'NEURON' if d_sc > 0 else 'AXIS')

    verdict, iface_name = verdict_name(g_sparse, g_flip, g_spec, iface)
    log(f'G-SPARSE {g_sparse} (active={n_act})')
    log(f'G-FLIP {g_flip} target={st_edit["target"]["flip"]:.3f} '
        f'holdout={st_edit["holdout"]["flip"]:.3f}')
    log(f'G-SPEC {g_spec} probe_rate={st_edit["probe_rate"]:.3f} '
        f'rand_flip={st_rand["target"]["flip"]:.3f} '
        f'(probe_ok={probe_ok} rand_ok={rand_ok})')
    log(f'INTERFACE {iface} (scoreA={iface_score(st_edit):.3f} '
        f'scoreC={iface_score(st_c):.3f} d={d_sc:.3f})')
    log(f'VERDICT {verdict} {iface_name}')

    # per-sentence raw values (P4157/4158 lesson)
    per = []
    for i, r in enumerate(rows):
        rec = dict(kind=r[0], key=r[1], sent=r[2],
                   margin_base=round(float(m_b[i]), 4))
        for a in arms:
            rec[f'margin_{a}'] = round(float(margins(arms[a], u_a, u_f)[i]), 4)
        per.append(rec)

    rep = dict(
        verdict=verdict, interface=iface_name,
        gates=dict(
            G_SPARSE=dict(label=g_sparse, active=int(n_act),
                          gate=f'<={G_SPARSE_HI} SPARSE/> {G_SPARSE_LO} DENSE'),
            G_FLIP=dict(label=g_flip, target=st_edit['target'],
                        holdout=st_edit['holdout'],
                        gate=f'target>={FLIP_T}, holdout>={FLIP_H}'),
            G_SPEC=dict(label=g_spec, probe_ok=bool(probe_ok),
                        rand_ok=bool(rand_ok),
                        probe_rate=st_edit['probe_rate'],
                        rand_target=st_rand['target'],
                        gate='probe<=1/5*target AND rand<=1/5*target'),
            INTERFACE=dict(label=iface, score_edit=iface_score(st_edit),
                           score_axis=iface_score(st_c), delta=round(d_sc, 4),
                           tie=INTERFACE_TIE)),
        anchors=dict(g_anchor_dev=dev, ga0_dev=dev0,
                     anchor_pred=round(pred, 3), anchor_obs=round(obs, 3),
                     anchor_rel=round(anchor_rel, 5),
                     realized_out_dev=dev_out, realized_in_reldev=dev_in,
                     axis_alpha=round(alpha, 5)),
        eps_solutions={f'{k:.0%}': (None if v is None else
                                    dict(lam=round(v['lam'], 6),
                                         active=int((v['beta'] != 0).sum()),
                                         res=round(v['res'], 2),
                                         l1=round(v['l1'], 1)))
                       for k, v in picked.items()},
        lasso_path=path_tbl,
        arms={k: v for k, v in st_edit.items()}, st_edit_in=st_in,
        st_rand=st_rand, st_axis_C=st_c, dose_arms=dose,
        active_neurons_sample=[int(x) for x in act5[:64]],
        per_sentence=per,
        meta=dict(phase='p4411', seed=SEED, n_rows=len(rows),
                  eps_fracs=EPS_FRACS, dh_norm=dh_norm,
                  target_frame='{q}{e}是一种水果。',
                  probes_frozen='polarity/tense/number 12 sentences '
                                '(frozen in script header)',
                  n_lam=N_LAM, fista_iters=FISTA_ITERS,
                  elapsed=time.time() - t0))
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    np.savez_compressed(os.path.join(RES, 'arms_states.npz'),
                        base=base, **{k: v for k, v in arms.items()},
                        beta5=beta5, beta_rand=beta_r, dh=dh)
    save_lines()
    log(f'elapsed={(time.time() - t0) / 60:.1f}min')
    return rep


# ------------------------------------------------------------------ selftest
def selftest():
    rng = np.random.default_rng(7)
    # st1: lasso recovers sparse ground truth (SPARSE branch)
    W = rng.normal(size=(60, 200)).astype(np.float32)
    beta_true = np.zeros(200, np.float32)
    beta_true[[3, 17, 92]] = [2.0, -1.5, 0.9]
    y = W @ beta_true
    sols = lasso_path(W, y, n_lam=30, iters=800, tol=1e-10)
    s = pick_solution(sols, np.linalg.norm(y), 0.01)
    assert s is not None and (s['beta'] != 0).sum() <= 12, \
        f'sparse recovery fail: active={(s["beta"] != 0).sum()}'
    assert s['res'] <= 0.01 * np.linalg.norm(y) + 1e-6
    log(f'st1 sparse recovery OK (active={(s["beta"] != 0).sum()})')

    # st2: dense ground truth -> min-L1 support approaches n (row-space
    # bound: active <= n generically), far above the sparse case; DENSE
    # gate labeling tested separately on synthetic counts (st2b)
    beta_d = rng.normal(size=200).astype(np.float32) * 0.5
    y2 = W @ beta_d
    sols2 = lasso_path(W, y2, n_lam=30, iters=800, tol=1e-10)
    s2 = pick_solution(sols2, np.linalg.norm(y2), 0.05)
    assert s2 is not None and (s2['beta'] != 0).sum() >= 0.7 * 60, \
        f'dense branch fail: active={(s2["beta"] != 0).sum()}'
    log(f'st2 dense-target support OK (active={(s2["beta"] != 0).sum()}/60)')

    # st2b: G-SPARSE labeling thresholds (synthetic counts, dimension-free)
    def label_active(n):
        return ('SPARSE' if n <= G_SPARSE_HI else
                'DENSE' if n > G_SPARSE_LO else 'INTERMEDIATE')
    assert label_active(200) == 'SPARSE'
    assert label_active(201) == 'INTERMEDIATE'
    assert label_active(2000) == 'INTERMEDIATE'
    assert label_active(2001) == 'DENSE'
    log('st2b sparse-labeling thresholds OK')

    # st3: lambda_max gives ~zero solution
    sols3 = lasso_path(W, y, n_lam=3, iters=100)
    assert (sols3[0]['beta'] != 0).sum() <= 2, 'lambda_max not killing l1'
    log('st3 lambda_max OK')

    # st4: flip_stats / probe_rate branch logic
    mb = np.array([-1.0, -2.0, 0.5, -3.0])
    ma = np.array([0.5, -0.1, 1.0, 0.2])
    fs = flip_stats(mb, ma)
    assert fs['n_valid'] == 3 and fs['n_flipped'] == 2 and \
        abs(fs['flip'] - 2 / 3) < 1e-9, fs
    assert probe_rate(np.array([-1.0, 0.5])) == 0.5
    log('st4 flip/probe logic OK')

    # st5: rand arm amplitude multiset preserved
    beta = np.zeros(50)
    beta[:6] = [3.0, -2.0, 1.0, -0.5, 0.25, 2.0]
    rb = rand_arm_beta(beta, seed=99)
    assert len(np.flatnonzero(rb != 0)) == 6
    assert set(np.round(np.abs(rb[rb != 0]), 9)) == \
        set(np.round(np.abs(beta[beta != 0]), 9))
    assert not np.array_equal(np.sort(np.flatnonzero(rb != 0)),
                              np.arange(6))
    log('st5 rand arm OK')

    # st6: verdict naming all branches legal + regex
    import re
    pat = re.compile(r'^EDIT_(SPARSE|INTERMEDIATE|DENSE)_'
                     r'(FLIP_PASS|FLIP_PARTIAL|FLIP_FAIL)_'
                     r'(SPEC_PASS|SPEC_FAIL)$')
    for a in ('SPARSE', 'INTERMEDIATE', 'DENSE'):
        for b in ('FLIP_PASS', 'FLIP_PARTIAL', 'FLIP_FAIL'):
            for c in ('SPEC_PASS', 'SPEC_FAIL'):
                v, i = verdict_name(a, b, c, 'TIE')
                assert pat.match(v) and i == 'INTERFACE_TIE'
    log('st6 verdict naming OK')

    # st7: INTERFACE score branch
    sa = dict(target=dict(flip=0.5), holdout=dict(flip=0.4),
              probe_rate=0.1)
    sc1 = dict(target=dict(flip=0.5), holdout=dict(flip=0.4),
               probe_rate=0.1)
    d0 = iface_score(sa) - iface_score(sc1)
    assert abs(d0) <= INTERFACE_TIE
    log('st7 interface tie OK')

    # st8: build_rows structure + probe families frozen
    rows = build_rows()
    kinds = {}
    for r in rows:
        kinds[r[0]] = kinds.get(r[0], 0) + 1
    assert kinds == dict(target=52, holdout=28, probe=12), kinds
    fams = [r[1] for r in rows if r[0] == 'probe']
    assert fams.count('极性') == 4 and fams.count('时态') == 4 \
        and fams.count('数') == 4
    log('st8 rows OK')
    log('selftest ALL PASS')
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    a = ap.parse_args()
    dict(selftest=selftest, smoke=smoke, main=main)[a.stage]()
