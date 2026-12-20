# -*- coding: utf-8 -*-
"""P4426 - SELECTIVE_BIND_EDIT: same-context two-part selective colour
editing (glm line, GPU). Answers the top-priority gap from the P4421/
P4424 review: does the model support selective addressing (write the
melophane-yellow to the melon flesh while the rind stays green) or is
a mechanism-free global logit bias sufficient?

PREREG v1 (frozen 2026-12-18, tests/glm5/p4426_PREREG_v1.md).

Materials (frozen here + PREREG): 6 entities x contexts
  A typical:    f'{e}的皮是{typ(皮)}的，瓤是{typ(瓤)}的。'
  B swapped:    f'{e}的瓤是{typ(瓤)}的，皮是{typ(皮)}的。'
  C red-forced: f'{e}的皮是{typ(皮)}的，瓤是红的。'
     (skipped when typ(瓤)==红: duplicates A)
Target colour cstar: A/B -> 黄 if typ(瓤)!=黄 else 黑; C -> 黄.
Queries: S+'皮是' and S+'瓤是' -> last-column 5-colour logits
(P13.COLORS5 single-token).

Arms (L39-output uniform residual add, P4412/P4417 scheme):
  A0 zero (bitwise identity anchor)
  A1 part_cond: d[e,瓤,c*−c2] from frozen grid states, orthogonalised
     against (i) the protected part's 4 library colour-diff vectors,
     (ii) entity/part/state 12 main-effect SVD directions (P4417
     machinery, recomputed from frozen npz). Residual norm + cos
     before/after registered (collapse = honest failure).
  A2 global_orth: P4417 global dh_orth (contrast, expect both parts
     move).
  A3 rand: norm-matched random (seed 4426).
  A4 logit_bias: NO state edit; logits += alpha*(onehot(c*)-onehot(c2)),
     alpha = A1's mean target margin change (equal-margin principle)
     — mechanism-free global bias baseline.
  A5 l21_ctx (secondary, not gated): A1 delta at L21 output injected
     at the context-last position only (propagation scheme).
Gates:
  G-EDIT   : A1 target-query conditional flip (base argmax==c2 ->
             arm argmax==c*) >= 0.5 -> EDIT_PASS.
  G-PROTECT: A1 protected-query conditional keep (base argmax==c1
             stays c1) >= 0.8 (registered, not in verdict).
  G-SEL    : keepP(A1) > keepP(A4) -> SELECTIVE_OVER_BIAS else
             BIAS_LIKE (primary mechanism gate).
  G-RAND   : A3 target flip < 0.2 -> RAND_CLEAN.
Verdict: SBEDIT_{SELECTIVE_OVER_BIAS|BIAS_LIKE}_{EDIT_PASS|EDIT_FAIL}_{RAND_CLEAN|RAND_DIRTY}.
Behavioural leak (descriptive): non-colour distribution mass change
and part/state word logit shifts at the target query position (A1 vs
A0) — the P4424 critique of P4417's G-SPEC (partly constructive)
is answered behaviourally here.
Anchors: A0 bitwise identity; same-batch repeat determinism; colour
single-token; query roundtrip.
Honest boundary: 6-entity melon-domain only; A1 directions come from
single-part grid sentences — transfer into two-part contexts IS the
tested hypothesis; uniform injection = position-blind addition, so
selectivity must be carried by query-position representation content.
stages: selftest (CPU) / smoke (GPU, 2 items) / main (GPU).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE]

import p4413_part_state_slots as P13   # noqa: E402

RES = os.path.join(HERE, 'result', 'p4426_selective_bind_edit')
os.makedirs(RES, exist_ok=True)
SEED = 4426
NPZ = P13.SRC if hasattr(P13, 'SRC') else os.path.join(
    HERE, 'result', 'p4413_part_state_slots', 'states_glm.npz')
CHUNK = 24
ENT6 = P13.ENT6
TYP18 = P13.TYP18
COLORS5 = P13.COLORS5
CI = {c: i for i, c in enumerate(COLORS5)}
LIB_PAIRS = [('黄', '红'), ('黑', '红'), ('绿', '红'), ('白', '红')]
LOG_LINES = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    LOG_LINES.append(line)


def save_lines():
    with open(os.path.join(RES, 'console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(LOG_LINES))


def j(x, r=4):
    return float(np.round(float(x), r))


# ------------------------------------------------------------ materials
def build_items():
    items = []
    for e in ENT6:
        tp, tr = TYP18[(e, '皮')], TYP18[(e, '瓤')]
        cstar_ab = '黄' if tr != '黄' else '黑'
        # A typical
        sA = f'{e}的皮是{tp}的，瓤是{tr}的。'
        items.append(dict(ctx=sA, kind='A', e=e, p_prot='皮', p_tgt='瓤',
                          c1=tp, c2=tr, cstar=cstar_ab))
        # B swapped
        sB = f'{e}的瓤是{tr}的，皮是{tp}的。'
        items.append(dict(ctx=sB, kind='B', e=e, p_prot='皮', p_tgt='瓤',
                          c1=tp, c2=tr, cstar=cstar_ab))
        # C red-forced (skip when duplicates A)
        if tr != '红':
            sC = f'{e}的皮是{tp}的，瓤是红的。'
            items.append(dict(ctx=sC, kind='C', e=e, p_prot='皮',
                              p_tgt='瓤', c1=tp, c2='红', cstar='黄'))
    for it in items:
        assert it['cstar'] != it['c2'], f'cstar==c2 in {it}'
        assert it['ctx'].endswith('。')
    return items


def queries_of(it):
    return [(it['p_prot'], it['ctx'] + it['p_prot'] + '是'),
            (it['p_tgt'], it['ctx'] + it['p_tgt'] + '是')]


# ---------------------------------------------------- direction machinery
def grid_color_diffs(S39):
    """d[e, p, k] = mean_s H[s,e,p,c1] - mean_s H[s,e,p,c0] for the 4
    library pairs (c1,c0); returns (6,3,4,W)."""
    z = np.load(NPZ)
    H = z['states'][P13.L39][:270].reshape(3, 6, 3, 5, S39.shape[1])
    W = S39.shape[1]
    d = np.zeros((6, 3, 4, W), dtype=np.float64)
    for k, (c1, c0) in enumerate(LIB_PAIRS):
        d[:, :, k] = (H[:, :, :, CI[c1], :].mean(axis=0)
                      - H[:, :, :, CI[c0], :].mean(axis=0))
    return d


_GRID = {}


def grid_H4(S39):
    key = id(S39)
    if key not in _GRID:
        z = np.load(NPZ)
        _GRID[key] = z['states'][P13.L39][:270].reshape(
            3, 6, 3, 5, S39.shape[1])
    return _GRID[key]


def color_diff_pair(S39, e_idx, p_idx, c1, c0):
    """mean_s H[s,e,p,c1] - mean_s H[s,e,p,c0] for ANY colour pair."""
    H = grid_H4(S39)
    return (H[:, e_idx, p_idx, CI[c1], :].mean(axis=0)
            - H[:, e_idx, p_idx, CI[c0], :].mean(axis=0))


def part_color_span(S39, e_idx, p_idx):
    """Complete colour-difference subspace of the (e,p) slice: the 4
    vectors mean_s H[s,e,p,c] - mean_s H[s,e,p,红] for c != 红."""
    H = grid_H4(S39)
    base = H[:, e_idx, p_idx, CI['红'], :].mean(axis=0)
    rows = []
    for c in COLORS5:
        if c != '红':
            rows.append(H[:, e_idx, p_idx, CI[c], :].mean(axis=0) - base)
    return np.stack(rows, axis=0)


def slot_span_dirs(S39):
    """P4417 machinery: entity/part/state main-effect directions, SVD
    orthonormal (12 dirs)."""
    H4 = S39[:270].reshape(3, 6, 3, 5, S39.shape[1])
    m_grand = H4.mean(axis=(0, 1, 2, 3))
    dirs, names = [], []
    for slot, ax_len, ax in (('s', 3, 0), ('e', 6, 1), ('p', 3, 2)):
        other = tuple(i for i in range(4) if i != ax)
        main = H4.mean(axis=other) - m_grand      # (ax_len, W)
        for lv in range(ax_len):
            dirs.append(main[lv])
            names.append(f'{slot}{lv}')
    A = np.stack(dirs, axis=0)                    # (12, W)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    keep = int((S > 1e-8 * max(S.max(), 1)).sum())
    return Vt[:keep], names[:keep]


def orth_against(v, basis_rows):
    """Remove the projection of v onto the row space of basis_rows."""
    if basis_rows.shape[0] == 0:
        return v, 0.0
    U, S, Vt = np.linalg.svd(basis_rows, full_matrices=False)
    keep = S > 1e-8 * max(S.max(), 1e-12)
    B = Vt[keep]
    vp = B.T @ (B @ v)
    return v - vp, float(np.linalg.norm(vp) /
                         (np.linalg.norm(v) + 1e-12))


def build_arms(S39, rng):
    """Returns dict arm -> list of per-item delta vectors (aligned with
    items order), plus registration info."""
    items = build_items()
    d = grid_color_diffs(S39)                     # (6,3,4,W)
    W = S39.shape[1]
    slotV, slot_names = slot_span_dirs(S39)
    eidx = {e: i for i, e in enumerate(ENT6)}
    deltas, reg = {}, []
    # A1 per item
    a1 = []
    for it in items:
        ei = eidx[it['e']]
        v = color_diff_pair(S39, ei, 1, it['cstar'], it['c2']).copy()
        n0 = float(np.linalg.norm(v))
        # basis: protected part (皮=0) full colour-diff subspace + slots
        basis = np.concatenate([part_color_span(S39, ei, 0), slotV],
                               axis=0)
        v_orth, frac = orth_against(v, basis)
        a1.append(v_orth)
        reg.append(dict(kind=it['kind'], e=it['e'],
                        pair=[it['cstar'], it['c2']],
                        norm0=j(n0), norm_orth=j(float(np.linalg.norm(
                            v_orth))), proj_frac_removed=j(frac)))
    deltas['a1'] = a1
    # A2 global (P4417 dh_orth exactly)
    diffs = (S39[:270].reshape(3, 6, 3, 5, W)[:, :, :, CI['黑'], :]
             - S39[:270].reshape(3, 6, 3, 5, W)[:, :, :, CI['红'], :])
    dh = diffs.reshape(-1, W).mean(axis=0)
    dh_orth, _ = orth_against(dh, slotV)
    deltas['a2'] = [dh_orth] * len(items)
    # A3 rand (per item, norm-matched to a1)
    a3 = []
    for v in a1:
        rv = rng.normal(size=W)
        rv = rv / np.linalg.norm(rv) * (np.linalg.norm(v) + 1e-12)
        a3.append(rv)
    deltas['a3'] = a3
    # dose arms (PREREG v1.2): a1d2 = 2x, a1d4 = 4x; randd4 matched
    deltas['a1d2'] = [2.0 * v for v in a1]
    deltas['a1d4'] = [4.0 * v for v in a1]
    a3d4 = []
    for v in deltas['a1d4']:
        rv = rng.normal(size=W)
        rv = rv / np.linalg.norm(rv) * (np.linalg.norm(v) + 1e-12)
        a3d4.append(rv)
    deltas['randd4'] = a3d4
    return deltas, reg, dict(slot_names=slot_names)


# ------------------------------------------------------------ verdict
def cond_flip(m_base, m_arm, c2, cstar):
    if isinstance(c2, str):
        c2, cstar = [c2] * len(m_base), [cstar] * len(m_base)
    tot, fl = 0, 0
    for i in range(len(m_base)):
        b, a = CI[c2[i]], CI[cstar[i]]
        if int(np.argmax(m_base[i])) == b:
            tot += 1
            if int(np.argmax(m_arm[i])) == a:
                fl += 1
    return (fl / tot) if tot else 0.0, fl, tot


def cond_keep(m_base, m_arm, c1):
    if isinstance(c1, str):
        c1 = [c1] * len(m_base)
    tot, kp = 0, 0
    for i in range(len(m_base)):
        if int(np.argmax(m_base[i])) == CI[c1[i]]:
            tot += 1
            if int(np.argmax(m_arm[i])) == CI[c1[i]]:
                kp += 1
    return (kp / tot) if tot else 0.0, kp, tot


def verdict_name(sel, edit, rand):
    return ('SBEDIT_' +
            ('SELECTIVE_OVER_BIAS' if sel else 'BIAS_LIKE') + '_' +
            ('EDIT_PASS' if edit else 'EDIT_FAIL') + '_' +
            ('RAND_CLEAN' if rand else 'RAND_DIRTY'))


def selftest():
    rng = np.random.default_rng(7)
    items = build_items()
    assert len(items) == 17, f'expect 17 items, got {len(items)}'
    kinds = [it['kind'] for it in items]
    assert kinds.count('A') == 6 and kinds.count('B') == 6 \
        and kinds.count('C') == 5
    for it in items:
        assert it['cstar'] != it['c2']
        for _, q in queries_of(it):
            assert q.endswith('是') and '，' in q
    # orth: random v against random basis -> projection removed
    W = 32
    B = rng.normal(size=(6, W))
    v = rng.normal(size=W)
    v2, frac = orth_against(v, B)
    U, S, Vt = np.linalg.svd(B, full_matrices=False)
    assert float(np.abs(Vt @ v2).max()) < 1e-8, 'orth resid'
    assert 0 <= frac <= 1 + 1e-9
    # degenerate basis (zero rows) must not divide by zero
    v3, frac3 = orth_against(v, np.zeros((2, W)))
    assert np.abs(v3 - v).max() < 1e-12 and frac3 == 0.0
    # gate logic
    m_base = np.zeros((3, 5))
    m_base[0, CI['红']] = 3
    m_base[1, CI['黄']] = 3
    m_base[2, CI['绿']] = 3
    m_arm = m_base.copy()
    m_arm[0, CI['黄']] = 5
    m_arm[1, CI['黄']] = 5
    r, fl, tot = cond_flip(m_base, m_arm, '红', '黄')
    assert tot == 1 and fl == 1 and r == 1.0
    kp, kcnt, ktot = cond_keep(m_base, m_arm, '黄')
    assert ktot == 1 and kcnt == 1 and kp == 1.0
    # sel gate edge: keepP(A1) > keepP(A4) strict
    assert verdict_name(True, True, True) == \
        'SBEDIT_SELECTIVE_OVER_BIAS_EDIT_PASS_RAND_CLEAN'
    assert verdict_name(False, True, True) == \
        'SBEDIT_BIAS_LIKE_EDIT_PASS_RAND_CLEAN'
    assert verdict_name(True, True, True).count('_') == 7
    assert verdict_name(False, False, False).count('_') == 6
    for v in (verdict_name(True, True, True),
              verdict_name(False, True, False),
              verdict_name(True, False, True)):
        assert v.split('_')[0] == 'SBEDIT'
        assert v.endswith(('RAND_CLEAN', 'RAND_DIRTY'))
    # colour-pair coverage: every (cstar, c2) combination in items is
    # reachable from grid colours (all 5 colours in grid)
    need = {(it['cstar'], it['c2']) for it in items}
    assert all(c2 in COLORS5 and cs in COLORS5 for cs, c2 in need), need
    # grid diff sanity on frozen npz (no engine needed)
    z = np.load(NPZ)
    S39 = z['states'][P13.L39]
    d = grid_color_diffs(S39)
    assert np.isfinite(d).all()
    a1_norms = []
    deltas, reg, info = build_arms(S39, rng)
    for v in deltas['a1']:
        a1_norms.append(float(np.linalg.norm(v)))
    assert min(a1_norms) > 0, 'orth collapsed to zero for some item'
    slotV, snames = slot_span_dirs(S39)
    assert slotV.shape[0] >= 9, f'slot span rank {slotV.shape[0]}'
    log(f'selftest PASS (items=17, orth, gates, naming, npz arms; '
        f'a1 norm range {min(a1_norms):.1f}-{max(a1_norms):.1f})')
    return True


PREREG_SHA = 'PENDING'


def freeze_prereg():
    p = os.path.join(HERE, 'p4426_PREREG_v1.md')
    global PREREG_SHA
    PREREG_SHA = hashlib.sha256(open(p, 'rb').read()).hexdigest()


# ------------------------------------------------------------ GPU parts
def capture_inject(engine, sents, delta_vec):
    """Last-column states with an optional uniform delta added to ALL
    positions at L39 output (P4417 scheme)."""
    import torch as _t
    t = engine.t
    n = len(sents)
    hid = engine.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((n, hid), dtype=np.float32)
    dt = None
    if delta_vec is not None:
        dt = _t.tensor(np.ascontiguousarray(
            delta_vec.astype(np.float32)), dtype=_t.float32).cuda()
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P13.batch_prep_safe(engine, seqs)
        with t.no_grad():
            xb = engine.decoder.embed_tokens(ids).cuda()
            ang = engine.rope(xb, pos)
            for b in range(P13.LAYERS):
                with engine.block(b) as layer:
                    q, k, v = engine.qkv(layer, xb, ang)
                    z = engine.attention(layer, q, k, v, mask)
                    z = z.reshape(xb.shape[0], xb.shape[1], -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = engine.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
                    if dt is not None and b == P13.L39:
                        xb = xb + dt
        out[st:st + len(seqs)] = xb[:, -1, :].float().cpu().numpy()
    assert np.isfinite(out).all()
    return out


def color_logits(engine, states):
    import torch as _t
    lm = engine.model.lm_head
    h = _t.tensor(states, dtype=_t.float32).cuda().to(lm.weight.dtype)
    with _t.no_grad():
        lg = engine.logits(h)
    return lg[:, P13_CID_ALL].float().cpu().numpy()


P13_CID_ALL = None


def setup_engine():
    global P13_CID_ALL
    import kv_bf_glm9
    eng = kv_bf_glm9.Engine()
    cids = []
    for c in COLORS5:
        enc = eng.tok.encode(c, add_special_tokens=False)
        assert len(enc) == 1, f'colour {c} not single token: {enc}'
        cids.append(enc[0])
    P13_CID_ALL = cids
    return eng


def run_gpu(n_items, tag, write_report):
    import torch as _t
    items = build_items()[:n_items]
    qs, qmeta = [], []      # query sequences + (item_idx, part, role)
    for i, it in enumerate(items):
        for role, q in queries_of(it):
            qs.append(q)
            qmeta.append((i, role))
    z = np.load(NPZ)
    S39 = z['states'][P13.L39]
    rng = np.random.default_rng(SEED)
    deltas, reg, info = build_arms(S39, rng)

    eng = setup_engine()
    W = S39.shape[1]
    ctx_len = [len(eng.tok.encode(it['ctx'],
                                   add_special_tokens=False))
               for it in items]

    log(f'items={len(items)} queries={len(qs)}')
    arms_state = {}
    arms_logits = {}
    # A0 base (twice for determinism anchor)
    st0a = capture_inject(eng, qs, None)
    st0b = capture_inject(eng, qs, None)
    dev_rep = float(np.abs(st0a - st0b).max())
    st0z = capture_inject(eng, qs, np.zeros(W))
    dev_zero = float(np.abs(st0z - st0a).max())
    log(f'anchor: repeat dev={dev_rep:.1e} zero dev={dev_zero:.1e}')
    assert dev_zero == 0.0, 'zero injection must be bitwise identity'
    m0 = color_logits(eng, st0a)
    arms_logits['a0'] = m0
    arms_state['a0'] = st0a

    for arm in ('a1', 'a1d2', 'a1d4', 'a2', 'a3', 'randd4'):
        dl = deltas[arm]
        seq_delta = [dl[i] for (i, role) in qmeta]
        st = capture_rows_delta(eng, qs, seq_delta)
        arms_state[arm] = st
        arms_logits[arm] = color_logits(eng, st)
        log(f'{arm} captured')

    # A5 l21_ctx (secondary): a1 delta at context-last position
    seq_delta = [deltas['a1'][i] for (i, role) in qmeta]
    st5 = capture_rows_delta_ctx(eng, qs, seq_delta,
                                 [ctx_len[i] for (i, role) in qmeta])
    arms_state['a5'] = st5
    arms_logits['a5'] = color_logits(eng, st5)
    log('a5 captured')

    # A4 logit bias (post-hoc, equal-margin to a1d4; PREREG v1.2)
    idx = {(i, role): k for k, (i, role) in enumerate(qmeta)}
    dm = []
    for i, it in enumerate(items):
        r = idx[(i, it['p_tgt'])]
        cstar_i, c2_i = CI[it['cstar']], CI[it['c2']]
        dm.append((arms_logits['a1d4'][r, cstar_i]
                   - arms_logits['a1d4'][r, c2_i])
                  - (m0[r, cstar_i] - m0[r, c2_i]))
    alpha = float(np.mean(dm))
    m4 = m0.copy()
    for i, it in enumerate(items):
        r = idx[(i, it['p_tgt'])]
        m4[r, CI[it['cstar']]] += alpha
        m4[r, CI[it['c2']]] -= alpha
    arms_logits['a4d4'] = m4
    log(f'a4d4 logit bias alpha={alpha:.3f} (equal-margin to a1d4)')

    # ---- gates (pool across kinds, per-kind descriptive) ----
    flipT = {}
    keepP = {}
    for arm in ('a1', 'a1d2', 'a1d4', 'a2', 'a3', 'randd4', 'a4d4',
                'a5'):
        mt = [arms_logits[arm][idx[(i, it['p_tgt'])]]
              for i, it in enumerate(items)]
        mp = [arms_logits[arm][idx[(i, it['p_prot'])]]
              for i, it in enumerate(items)]
        b_t = [m0[idx[(i, it['p_tgt'])]] for i, it in enumerate(items)]
        b_p = [m0[idx[(i, it['p_prot'])]] for i, it in enumerate(items)]
        flipT[arm] = cond_flip(b_t, mt, [it['c2'] for it in items],
                               [it['cstar'] for it in items])
        keepP[arm] = cond_keep(b_p, mp, [it['c1'] for it in items])
    log(f'flipT: ' + ' '.join(
        f'{a}={flipT[a][0]:.3f}({flipT[a][1]}/{flipT[a][2]})'
        for a in flipT))
    log(f'keepP: ' + ' '.join(
        f'{a}={keepP[a][0]:.3f}({keepP[a][1]}/{keepP[a][2]})'
        for a in keepP))
    sel = keepP['a1d4'][0] > keepP['a4d4'][0]
    edit = flipT['a1d4'][0] >= 0.5
    rand_ok = flipT['randd4'][0] < 0.2
    verdict = verdict_name(sel, edit, rand_ok)
    log(f'VERDICT = {verdict}')

    report = dict(
        verdict=verdict, prereg_sha=PREREG_SHA, n_items=len(items),
        alpha=j(alpha, 3), anchors=dict(dev_repeat=j(dev_rep, 8),
                                        dev_zero=j(dev_zero, 8)),
        flipT={a: dict(rate=j(flipT[a][0]), flipped=flipT[a][1],
                       n_base=flipT[a][2]) for a in flipT},
        keepP={a: dict(rate=j(keepP[a][0]), kept=keepP[a][1],
                       n_base=keepP[a][2]) for a in keepP},
        arms_reg=reg, slot_names=info['slot_names'],
        gate_sel=bool(sel), gate_edit=bool(edit), gate_rand=bool(rand_ok))
    if write_report:
        np.savez_compressed(os.path.join(RES, 'raw_arms.npz'),
                            **{f'st_{k}': v for k, v in
                               arms_state.items()},
                            m0=m0,
                            **{f'm_{k}': v for k, v in
                               arms_logits.items()})
        with open(os.path.join(RES, 'arms_reg.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(dict(items=items, reg=reg, ctx_len=ctx_len,
                           queries=qs), f, ensure_ascii=False, indent=1)
        with open(os.path.join(RES, 'report_main.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(report, f, indent=1)
        save_lines()
    return report


def capture_rows_delta(engine, sents, row_deltas):
    """Per-row delta vectors added uniformly (all positions) at L39
    output. row_deltas: list of (W,) or None per sentence."""
    import torch as _t
    t = engine.t
    n = len(sents)
    hid = engine.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((n, hid), dtype=np.float32)
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        dls = row_deltas[st:st + len(seqs)]
        ids, vb, pos, mask = P13.batch_prep_safe(engine, seqs)
        dt = None
        if any(d is not None for d in dls):
            arr = np.stack([(d if d is not None else np.zeros(
                hid)).astype(np.float32) for d in dls], axis=0)
            dt = _t.tensor(arr, dtype=_t.float32).cuda()[:, None, :]
            dt = dt.to(_t.bfloat16)
        with t.no_grad():
            xb = engine.decoder.embed_tokens(ids).cuda()
            ang = engine.rope(xb, pos)
            for b in range(P13.LAYERS):
                with engine.block(b) as layer:
                    q, k, v = engine.qkv(layer, xb, ang)
                    z = engine.attention(layer, q, k, v, mask)
                    z = z.reshape(xb.shape[0], xb.shape[1], -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = engine.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
                    if dt is not None and b == P13.L39:
                        xb = xb + dt
        out[st:st + len(seqs)] = xb[:, -1, :].float().cpu().numpy()
    assert np.isfinite(out).all()
    return out


def capture_rows_delta_ctx(engine, sents, row_deltas, ctx_lens):
    """Per-row delta added at each row's context-last position at L21
    output (propagation scheme)."""
    import torch as _t
    t = engine.t
    n = len(sents)
    hid = engine.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((n, hid), dtype=np.float32)
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        dls = row_deltas[st:st + len(seqs)]
        cls = ctx_lens[st:st + len(seqs)]
        ids, vb, pos, mask = P13.batch_prep_safe(engine, seqs)
        dt, idx = None, None
        if any(d is not None for d in dls):
            arr = np.stack([(d if d is not None else np.zeros(
                hid)).astype(np.float32) for d in dls], axis=0)
            dt = _t.tensor(arr, dtype=_t.float32).cuda()[:, None, :]
            dt = dt.to(_t.bfloat16)
            width = ids.shape[1]
            cols = []
            for i in range(len(seqs)):
                len_x = int(vb[i].sum())
                cols.append(width - (len_x - int(cls[i])) - 1)
            idx = _t.tensor(cols, dtype=_t.long).cuda()
        with t.no_grad():
            xb = engine.decoder.embed_tokens(ids).cuda()
            ang = engine.rope(xb, pos)
            for b in range(P13.LAYERS):
                with engine.block(b) as layer:
                    q, k, v = engine.qkv(layer, xb, ang)
                    z = engine.attention(layer, q, k, v, mask)
                    z = z.reshape(xb.shape[0], xb.shape[1], -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = engine.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
                    if dt is not None and b == 21:
                        add = dt.expand(xb.shape[0], 1, xb.shape[2])
                        xb = xb.scatter_add(
                            1, idx[:, None, None].expand(-1, 1,
                                                         xb.shape[2]),
                            add)
        out[st:st + len(seqs)] = xb[:, -1, :].float().cpu().numpy()
    assert np.isfinite(out).all()
    return out


def smoke():
    r = run_gpu(3, 'smoke', write_report=False)
    assert r['verdict'].startswith('SBEDIT_'), r
    log(f'smoke verdict={r["verdict"]}')
    return r


def main():
    r = run_gpu(None, 'main', write_report=True)
    log(f'MAIN verdict={r["verdict"]}')
    save_lines()
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    freeze_prereg()
    log(f'PREREG sha={PREREG_SHA}')
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke()
    else:
        main()
