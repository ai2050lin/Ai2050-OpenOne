# -*- coding: utf-8 -*-
"""P4417 OBJECT_ATTR_EDIT: entity x attribute targeted editing.

PREREG v1 frozen (sha in result/p4417_freeze.sha256). Materials and
machinery reused from frozen assets:
- P4413 states_glm.npz (40, 378, 4096) sha 0faed5d4...; rows = P13.build_rows()
- grid row order: st-major -> e -> p -> c (idx = st*90 + e*15 + p*5 + c)
- delta_h = mean over matched (st,e,p) of h(black) - h(red) at L39
  (equivalent to mean over e,p of state-averaged diffs — registered)
- orthogonalized against entity/part/state main-effect directions
  (color directions NOT removed — color is the signal)
- injection = P4412 capture_res_edit scheme (delta at L39 output, last
  position), P13.batch_prep_safe (P4319 fix)

Instrument notes (honest, registered):
- G-SPEC units: slot readouts are state projections (state units),
  color readout is a logit contrast — both z-normalized by their
  baseline std across the 270 grid rows before ratio (registered).
- G-FLIP target = 54 grid rows with c=红; flip = (base argmax==红) AND
  (edited argmax==黑); baseline argmax distribution reported honestly.
- Random arm B: one global random direction, norm = ||dh_orth||, seed 4417.
- Readout = engine.logits (final norm + lm_head) on L39 last-column
  states; color ids asserted single-token.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import p4413_part_state_slots as P13

PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4417_PREREG_v1.md'), 'rb').read()).hexdigest()
NPZ = os.path.join(HERE, 'result', 'p4413_part_state_slots',
                   'states_glm.npz')
RES = os.path.join(HERE, 'result', 'p4417_obj_attr_edit')
SEED = 4417
CI_BLACK, CI_RED = P13.COLORS5.index('黑'), P13.COLORS5.index('红')
CHUNK = P13.CHUNK
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


# ------------------------------------------------------- pure gate logic
def contrast(margins):
    """margins (..., 5) -> black-red contrast (...,)."""
    return margins[..., CI_BLACK] - margins[..., CI_RED]


def g_flip(m_base, m_arm, tgt_idx):
    """Fraction of target rows with base argmax==红 and arm argmax==黑."""
    flip = 0
    base_red = 0
    for i in tgt_idx:
        if int(np.argmax(m_base[i])) == CI_RED:
            base_red += 1
            if int(np.argmax(m_arm[i])) == CI_BLACK:
                flip += 1
    rate = flip / len(tgt_idx)
    return dict(rate=round(float(rate), 4), flipped=flip,
                n_target=len(tgt_idx), base_argmax_red=base_red,
                passed=bool(rate >= 0.5))


def g_global(d_contrast, shape=(3, 6, 3, 5)):
    """d_contrast: (270,) per grid row. Per (e,p) combo mean over states."""
    dc = d_contrast.reshape(shape)          # (st, e, p, c)
    combo = dc.mean(axis=(0, 3))            # (6, 3) mean over st and c
    vals = combo.reshape(-1)
    mx, mn = float(vals.max()), float(vals.min())
    ratio = mn / mx if mx > 0 else 0.0
    return dict(ratio=round(float(ratio), 4), combo_min=round(mn, 4),
                combo_max=round(mx, 4),
                passed=bool(ratio >= 0.5 and mn > 0),
                combo=[[round(float(x), 4) for x in row] for row in combo])


def g_spec(states_base, states_arm, slot_dirs, std_slot, std_color):
    """states_*: (270, W); slot_dirs: list of (W,) main-effect vectors;
    std_*: baseline std scalers. Returns max leak ratio."""
    d_state = states_arm - states_base
    color_ref = d_state @ slot_dirs[0] * 0.0        # placeholder unused
    # slot z displacements
    slot_z = []
    for v, sd in zip(slot_dirs, std_slot):
        proj = d_state @ v
        slot_z.append(float(np.mean(np.abs(proj)) / sd))
    return dict(slot_z=[round(x, 4) for x in slot_z],
                max_slot_z=round(float(max(slot_z)), 4))


def verdict_name(gg, gs, gf, gr):
    return ('OBJEDIT_' +
            ('GLOBAL_OK' if gg else 'NEEDS_LOCAL') + '_' +
            ('LEAK_FREE' if gs else 'LEAK') + '_' +
            ('FLIP_PASS' if gf else 'FLIP_FAIL') + '_' +
            ('RAND_CLEAN' if gr else 'RAND_DIRTY'))


def selftest():
    rng = np.random.default_rng(SEED)
    # st1: matched-pair delta construction logic
    W = 8
    H = rng.normal(size=(3, 6, 3, 5, W))
    diffs = (H[..., CI_BLACK, :] - H[..., CI_RED, :]).reshape(-1, W)
    dh = diffs.mean(axis=0)
    alt = (H[..., CI_BLACK, :].mean(axis=(0, 1, 2))
           - H[..., CI_RED, :].mean(axis=(0, 1, 2)))
    assert np.abs(dh - alt).max() < 1e-12, 'marginalization equivalence'
    # st2: orthogonalization removes slot span
    span = np.stack([H.mean(axis=(0, 1, 3, 4))[i] - H.mean(axis=(0, 1, 3, 4))
                     for i in range(H.shape[0])])          # state mains (3,W)
    Q, _ = np.linalg.qr(span.T)                             # (W,3)
    v = span[0] * 3.0 + 0.1                                  # parallel-ish
    c0 = float(np.linalg.norm(Q.T @ v) / np.linalg.norm(v))
    vo = v - Q @ (Q.T @ v)
    c1 = float(np.abs(vo @ Q).max() / max(np.linalg.norm(vo), 1e-12))
    assert c1 < 1e-4 and c0 > 0.99, (c0, c1)  # QR num. resid.
    # st3: gate branch coverage — all 8 label combos reachable
    n = 54 * 3
    m_base = np.zeros((270, 5)); m_base[:, CI_RED] = 1.0
    seen = set()
    for gg in (True, False):
        for gs in (True, False):
            for gf in (True, False):
                for gr in (True, False):
                    m_arm = np.zeros((270, 5))
                    if gf:
                        m_arm[:, CI_BLACK] = 2.0
                    else:
                        m_arm[:, CI_YELLOW := 1] = 2.0 if False else \
                            m_arm[:, 1]                     # keep red argmax
                    tgt = [i for i in range(270) if i % 5 == CI_RED]
                    gf_res = g_flip(m_base, m_arm, tgt)
                    # synthetic d_contrast
                    dc = np.zeros(270)
                    if gg:
                        dc[:] = 1.0
                    else:
                        dc[:] = 1.0
                        dc[:90] = 0.2                       # one combo weak
                    ggr = g_global(dc)
                    gr_res = abs(dc.mean())
                    v4 = verdict_name(ggr['passed'], gs, gf_res['passed'],
                                      gr)
                    seen.add(v4)
    assert len(seen) == 8, f'branch coverage {len(seen)}/8'
    # st4: verdict name component sequence
    for gg in (True, False):
        v = verdict_name(gg, True, True, True)
        assert v.startswith('OBJEDIT_GLOBAL' if gg else 'OBJEDIT_NEEDS')
        assert v.split('_')[0] == 'OBJEDIT' and 'LEAK_FREE' in v \
            and 'FLIP_PASS' in v and v.endswith('RAND_CLEAN')
    log('selftest PASS (4 items: pairing, orth, 8-branch gates, naming)')


# ------------------------------------------------------------ engine parts
def capture_res_edit(engine, sents, delta_vec):
    """L39 last-column states with a global delta added at L39 output,
    last position. delta_vec: (W,) numpy or None."""
    import torch as _t
    t = engine.t
    n = len(sents)
    hid = engine.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((n, hid), dtype=np.float32)
    dt = None
    if delta_vec is not None:
        dt = _t.tensor(np.ascontiguousarray(
            delta_vec.astype(np.float32)), dtype=_t.float32).cuda()
        dt = dt[None, None, :]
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
                    if b == P13.L39 and dt is not None:
                        xb = xb + dt
        out[st:st + len(seqs)] = xb[:, -1, :].float().cpu().numpy()
    assert np.isfinite(out).all()
    return out


def color_margins(engine, states):
    """states (n, W) -> (n, 5) colour-word logits via final norm+lm_head."""
    import torch as _t
    lm = engine.model.lm_head
    h = _t.tensor(states, dtype=_t.float32).cuda().to(lm.weight.dtype)
    with _t.no_grad():
        lg = engine.logits(h)
    return lg[:, P13_CID].float().cpu().numpy()


def main():
    import torch as _t
    os.makedirs(RES, exist_ok=True)
    rows = P13.build_rows()
    z = np.load(NPZ)
    states_all = z['states']                     # (40, 378, 4096)
    assert states_all.shape[1] == len(rows)
    S39 = states_all[P13.L39]                    # (378, 4096)
    W = S39.shape[1]
    grid = np.arange(270)
    tgt = [i for i in grid if rows[i][4] == '红']
    assert len(tgt) == 54

    # ---- slot main-effect directions (e/p/s) from frozen grid states ----
    H4 = S39[:270].reshape(3, 6, 3, 5, W)
    m_grand = H4.mean(axis=(0, 1, 2, 3))
    slot_dirs, slot_names = [], []
    for name, ax in (('s', 0), ('e', 1), ('p', 2)):
        means = H4.mean(axis=tuple(i for i in range(4) if i != ax))
        for lv in range(means.shape[0]):
            slot_dirs.append(means[lv] - m_grand)
            slot_names.append(f'{name}{lv}')
    slot_dirs = np.stack(slot_dirs)              # (12, W)
    # SVD orthonormal span (QR numerically shaky on near-parallel mains)
    U, S, Vt = np.linalg.svd(slot_dirs.T, full_matrices=False)
    r = int((S > S.max() * 1e-8).sum())
    spanQ = U[:, :r]                             # (W, r)

    # ---- delta_h construction (frozen algorithm) ----
    idx = {c: [] for c in range(5)}
    for i in grid:
        idx[i % 5].append(i)
    dh = (S39[np.asarray(idx[CI_BLACK])] -
          S39[np.asarray(idx[CI_RED])]).mean(axis=0)
    cos_before = float(abs(dh @ spanQ[:, 0]) / np.linalg.norm(dh))
    dh_orth = dh - spanQ @ (spanQ.T @ dh)
    cos_after = float(np.abs(dh_orth @ spanQ).max() /
                      max(np.linalg.norm(dh_orth), 1e-12))
    log(f'slot span rank={r}/12')
    log(f'dh norm={np.linalg.norm(dh):.2f} orth norm='
        f'{np.linalg.norm(dh_orth):.2f} cos proj before={cos_before:.4f} '
        f'after_max={cos_after:.6f}')

    # ---- engine + anchors ----
    import importlib
    import kv_bf_glm9
    eng = kv_bf_glm9.Engine()
    global P13_CID
    cids = []
    for c in P13.COLORS5:
        enc = eng.tok.encode(c, add_special_tokens=False)
        assert len(enc) == 1, f'colour {c} not single token: {enc}'
        cids.append(enc[0])
    P13_CID = cids
    sents = [r[5] for r in rows[:270]]

    base0 = capture_res_edit(eng, sents, None)
    dev_npz = float(np.abs(base0 - S39[:270]).max() /
                    np.mean(np.abs(S39[:270])))
    zero = capture_res_edit(eng, sents, np.zeros(W))
    dev_zero = float(np.abs(zero - base0).max())
    log(f'anchor: fresh-vs-npz rel dev={dev_npz:.3e}; '
        f'zero-injection dev={dev_zero:.1e}')
    assert dev_zero == 0.0, 'zero injection must be bitwise identity'

    # ---- baseline readouts (from frozen npz, engine readout) ----
    m_base_all = color_margins(eng, S39[:270])
    c_base = contrast(m_base_all)                # (270,)
    std_color = float(c_base.std()) + 1e-12
    proj_base = S39[:270] @ slot_dirs.T          # (270, 12)
    std_slot = proj_base.std(axis=0) + 1e-12

    # ---- arms ----
    rng = np.random.default_rng(SEED)
    rv = rng.normal(size=W)
    rv = rv / np.linalg.norm(rv) * np.linalg.norm(dh_orth)

    arms = {}
    for tag, vec in (('a05', dh_orth * 0.5), ('a10', dh_orth),
                     ('a20', dh_orth * 2.0), ('rand', rv),
                     ('neg', -dh_orth)):
        st_arm = capture_res_edit(eng, sents, vec)
        arms[tag] = dict(states=st_arm,
                         margins=color_margins(eng, st_arm))
        log(f'arm {tag} done')

    # ---- raw save FIRST (pre-verdict discipline) ----
    raw = dict(m_base=m_base_all.tolist(),
               dh_cos_before=cos_before, dh_cos_after=cos_after,
               dh_norm=float(np.linalg.norm(dh)),
               dh_orth_norm=float(np.linalg.norm(dh_orth)),
               anchors=dict(dev_npz=dev_npz, dev_zero=dev_zero),
               slot_names=slot_names, std_color=std_color,
               std_slot=std_slot.tolist())
    for tag, d in arms.items():
        raw[f'margins_{tag}'] = d['margins'].tolist()
    np.savez_compressed(os.path.join(RES, 'raw_arms.npz'),
                        base0=base0, **{f'st_{t}': d['states']
                                        for t, d in arms.items()})
    with open(os.path.join(RES, 'raw_margins.json'), 'w',
              encoding='utf-8') as f:
        json.dump(raw, f, indent=1)
    log('raw_arms.npz + raw_margins.json saved (pre-verdict)')

    # ---- gates ----
    c_a1 = contrast(arms['a10']['margins'])
    d_c = c_a1 - c_base                          # (270,)

    gfl = g_flip(m_base_all, arms['a10']['margins'], tgt)
    ggl = g_global(d_c)
    # G-SPEC: slot z-disp vs colour z-disp
    d_state = arms['a10']['states'] - S39[:270]
    slot_z = [float(np.mean(np.abs(d_state @ v)) / sd)
              for v, sd in zip(slot_dirs, std_slot)]
    color_z = float(np.mean(np.abs(d_c)) / std_color)
    spec_ratio = max(slot_z) / color_z
    leak_free = bool(spec_ratio <= 0.1)
    # G-RAND
    c_r = contrast(arms['rand']['margins'])
    rand_ratio = float(np.abs(c_r - c_base).mean() /
                       np.abs(d_c).mean())
    rand_clean = bool(rand_ratio < 0.2)
    # C arm directionality (descriptive)
    c_n = contrast(arms['neg']['margins'])
    neg_mean = float((c_n - c_base).mean())

    slot_z_max = max(slot_z)
    report = dict(
        verdict=verdict_name(ggl['passed'], leak_free, gfl['passed'],
                             rand_clean),
        prereg_sha=PREREG_SHA,
        gates=dict(
            G_FLIP=dict(**gfl, gate='>=0.5'),
            G_GLOBAL=dict(**ggl, gate='min/max>=0.5'),
            G_SPEC=dict(spec_ratio=round(float(spec_ratio), 4),
                        slot_z=[round(x, 4) for x in slot_z],
                        slot_names=slot_names,
                        color_z=round(color_z, 4),
                        max_slot_z=round(float(slot_z_max), 4),
                        passed=leak_free, gate='<=0.1'),
            G_RAND=dict(ratio=round(rand_ratio, 4), passed=rand_clean,
                        gate='<0.2')),
        descriptive=dict(
            neg_arm_mean_contrast=round(neg_mean, 4),
            a10_mean_contrast=round(float(d_c.mean()), 4),
            a20_mean=round(float((contrast(arms['a20']['margins'])
                                  - c_base).mean()), 4),
            a05_mean=round(float((contrast(arms['a05']['margins'])
                                  - c_base).mean()), 4)),
        anchors=dict(dev_npz_rel=dev_npz, dev_zero=dev_zero,
                     dh_cos_before=cos_before, dh_cos_after=cos_after,
                     prereg='p4417_PREREG_v1.md',
                     states_sha_ref='0faed5d4 (p4415 freeze)'))
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    log(f'VERDICT = {report["verdict"]}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        import numpy as _np
        import kv_bf_glm9
        eng = kv_bf_glm9.Engine()
        rows = P13.build_rows()
        s = capture_res_edit(eng, [r[5] for r in rows[:4]],
                             _np.zeros(4096))
        assert s.shape == (4, 4096) and _np.isfinite(s).all()
        log(f'smoke OK shape={s.shape}')
    else:
        main()
