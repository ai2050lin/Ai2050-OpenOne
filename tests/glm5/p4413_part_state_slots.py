# -*- coding: utf-8 -*-
"""P4413 - PART_STATE_SLOTS: part & state slot factorial decomposition
(glm line). Preceding phase for OBJECT_ATTR_EDIT: its verdict decides
the target delta_h writing form (global vs entity x part corrected).

PREREG v1 (frozen 2026-12-17 09:27, tests/glm5/p4413_PREREG_v1.md).
Materials (deterministic, frozen here + PREREG):
  GRID    6 entities 西瓜/苹果/香蕉/桃子/橘子/猕猴桃 x 3 parts 皮/瓤/核
          x 3 states 新鲜的/熟透的/放久了的 x 5 colours 红/黄/绿/白/黑
          = 270 rows f'{st}{e}，{p}是{c}的。'
  NOST    no-state anchors f'{e}，{p}是{c}的。' = 90 rows (descriptive
          contrast set)
  TYP18   per (entity, part) typical-colour behavioural anchors = 18
          rows f'{e}的{p}是{tc}的。' (not in grid statistics; margins
          descriptive only). Typical colours frozen in TYP18 dict.
Slots: state(S) x entity(E) x part(P) x colour(C), dims (3,6,3,5).
Analyses at L39 last column (frozen primary), full 40-layer capture
saved for descriptive bands (P4284 precedent):
  A1 exact constructive orthogonal 4-factor ANOVA (P4284 anova machinery,
     generalized dims/slots, local copy — frozen module untouched).
  A2 energy ledger: mains/6 pairwise interactions/residual + conservation.
  A3 permutation nulls (full-cell residual reallocation, P4284 method,
     generalized) for all 6 pairs, n_perm=2000, seed 4413, q999.
  A4 token-length note: 放久了的 is 4 chars vs 3 for the other states ->
     state main effect carries a +1-char confound. Registered
     supplementary length-matched sub-analysis: states {新鲜的,熟透的}
     (both 3 chars) sub-grid (2,6,3,5) ANOVA -> state effect without
     length confound. G-STATE decided on the full-grid preregistered
     formula; the sub-analysis is corroborative evidence, reported.
Gates (PREREG v1 §3, at L39):
  G-PART:  part main-effect fraction >=3% -> PART_HIT; <1% ->
           PART_ABSENT; [1%,3%) -> PART_SMALL (gap-fill branch,
           registered: PREREG names two branches only).
  G-STATE: state main >=2% AND P2 (state x colour) permutation
           significant q999 -> STATE_HIT else STATE_ABSENT.
  G-BIND:  entity x part interaction fraction > entity x colour ->
           BIND_ENTITY_PART else BIND_COLOR_SIDE (P1 direction test).
  G-EDIT:  additive-reconstruction residual fraction <15% ->
           EDIT_ADDITIVE else EDIT_GEAR (H4 core deliverable).
H3: part x state permutation significance registered (descriptive).
Verdict: PSLOT_{PART_*}_{STATE_*}_{BIND_*}_{EDIT_*} — all branches
legal. Honest boundary: 6-entity small grid = mechanism-shape
measurement, not a colour-coverage census; 3 discrete states, no
"continuous time" claims.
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

RES = os.path.join(HERE, 'result', 'p4413_part_state_slots')
os.makedirs(RES, exist_ok=True)
SEED = 4413
LAYERS = P45.LAYERS
L39 = LAYERS - 1
CHUNK = 48
ENT6 = ['西瓜', '苹果', '香蕉', '桃子', '橘子', '猕猴桃']
PARTS = ['皮', '瓤', '核']
STATES = ['新鲜的', '熟透的', '放久了的']
COLORS5 = ['红', '黄', '绿', '白', '黑']
# typical colour per (entity, part) — behavioural anchors, descriptive
TYP18 = {('西瓜', '皮'): '绿', ('西瓜', '瓤'): '红', ('西瓜', '核'): '黑',
         ('苹果', '皮'): '红', ('苹果', '瓤'): '白', ('苹果', '核'): '黑',
         ('香蕉', '皮'): '黄', ('香蕉', '瓤'): '白', ('香蕉', '核'): '黑',
         ('桃子', '皮'): '红', ('桃子', '瓤'): '黄', ('桃子', '核'): '黑',
         ('橘子', '皮'): '黄', ('橘子', '瓤'): '黄', ('橘子', '核'): '白',
         ('猕猴桃', '皮'): '黑', ('猕猴桃', '瓤'): '绿', ('猕猴桃', '核'): '白'}
SLOTS = ['s', 'e', 'p', 'c']
SLOT_AX = {s: i for i, s in enumerate(SLOTS)}
DIMS = [len(STATES), len(ENT6), len(PARTS), len(COLORS5)]
N_PERM = 2000
G_PART_HI, G_PART_LO = 0.03, 0.01
G_STATE_FRAC = 0.02
G_EDIT_RES = 0.15

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines():
    with open(os.path.join(RES, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


def build_rows():
    rows = []
    for st in STATES:
        for e in ENT6:
            for p in PARTS:
                for c in COLORS5:
                    rows.append(('grid', st, e, p, c,
                                 f'{st}{e}，{p}是{c}的。'))
    for e in ENT6:
        for p in PARTS:
            for c in COLORS5:
                rows.append(('nost', '', e, p, c, f'{e}，{p}是{c}的。'))
    for e in ENT6:
        for p in PARTS:
            tc = TYP18[(e, p)]
            rows.append(('typ', '', e, p, tc, f'{e}的{p}是{tc}的。'))
    assert len(rows) == 270 + 90 + 18
    return rows


def material_check(tok, rows):
    for *_, s in rows:
        enc = tok.encode(s, add_special_tokens=False)
        assert tok.decode(enc) == s, f'roundtrip fail: {s!r}'


def batch_prep_safe(model, seqs):
    """P45.batch_prep with width=((mx+8)//8)*8 — fixes the latent
    assert when the longest sentence has token count exactly a multiple
    of 8 (registered P4319 lesson). Otherwise bitwise identical."""
    t = model.t
    encs = [model.tok.encode(s, add_special_tokens=False) for s in seqs]
    mx = max(len(x) for x in encs)
    width = ((mx + 8) // 8) * 8
    assert mx < width
    n = len(encs)
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long,
                 device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(encs):
        ids[i, -len(x):] = t.tensor(x, device='cuda')
        vb[i, -len(x):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask


def capture(model, rows, tag, n_layers=None):
    t = model.t
    nl = LAYERS if n_layers is None else n_layers
    n = len(rows)
    hid = model.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((nl, n, hid), dtype=np.float32)
    sents = [r[5] for r in rows]
    done = 0
    t0 = time.time()
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = batch_prep_safe(model, seqs)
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


def ga0(model, rows):
    s1 = capture(model, rows[:8], 'ga0_r1', n_layers=3)
    s2 = capture(model, rows[:8], 'ga0_r2', n_layers=3)
    dev = float(np.abs(s1 - s2).max())
    assert dev == 0.0, f'G-A0 fail dev={dev}'
    return dev


# ------------------------------------------------------------------ ANOVA
def anova_layer(H):
    """Exact constructive orthogonal 4-factor decomposition (P4284
    machinery generalized to DIMS/SLOTS). H: (n1,n2,n3,n4,W)."""
    m = H.mean(axis=(0, 1, 2, 3))
    mains = {}
    for s in SLOTS:
        ax = tuple(i for i in range(4) if i != SLOT_AX[s])
        mains[s] = H.mean(axis=ax) - m
    ints = {}
    for i in range(4):
        for j in range(i + 1, 4):
            s, t = SLOTS[i], SLOTS[j]
            ax = tuple(x for x in range(4)
                       if x not in (SLOT_AX[s], SLOT_AX[t]))
            G = H.mean(axis=ax)                     # (ds, dt, W)
            row = G.mean(axis=1, keepdims=True)     # (ds, 1, W)
            col = G.mean(axis=0, keepdims=True)     # (1, dt, W)
            ints[(s, t)] = G - row - col + m
    pred = m.copy()
    for s in SLOTS:
        shape = [1, 1, 1, 1, mains[s].shape[1]]
        shape[SLOT_AX[s]] = mains[s].shape[0]
        pred = pred + mains[s].reshape(shape)
    for (s, t), I in ints.items():
        shape = [1, 1, 1, 1, I.shape[2]]
        shape[SLOT_AX[s]] = I.shape[0]
        shape[SLOT_AX[t]] = I.shape[1]
        pred = pred + I.reshape(shape)
    res = H - pred
    return m, mains, ints, res


def energies(m, mains, ints, res, H):
    """Full-grid energies with compressed-shape broadcast scaling."""
    N = int(np.prod(H.shape[:4]))
    tot = float(((H - m) ** 2).sum())
    e_main = {s: float((mains[s] ** 2).sum()) * (N / mains[s].shape[0])
              for s in SLOTS}
    e_int = {f'{s}{t}': float((I ** 2).sum()) * (N / (I.shape[0] * I.shape[1]))
             for (s, t), I in ints.items()}
    e_res = float((res ** 2).sum())
    return tot, e_main, e_int, e_res


def perm_null_pair(Hb, resb, s, t, n_perm=N_PERM, seed=SEED):
    """Full-cell residual reallocation null (P4284 method, generalized
    dims). Hb: (nL, n1..n4, W)."""
    sa, ta = SLOT_AX[s] + 1, SLOT_AX[t] + 1
    G = np.moveaxis(Hb, [sa, ta], [1, 2]).mean(
        axis=(3, 4))                                # (nL, ds, dt, W)
    nL, ds, dt, W = G.shape
    NCELL = int(np.prod(Hb.shape[1:5]))
    scale = NCELL / (ds * dt)
    resf = resb.reshape(nL, NCELL, W)
    shape4 = list(Hb.shape[1:5]) + [Hb.shape[-1]]   # dims + W

    def inter_energy(M):
        row = M.mean(axis=2, keepdims=True)
        col = M.mean(axis=1, keepdims=True)
        tot = M.mean(axis=(1, 2), keepdims=True)
        I = M - row - col + tot
        return float((I ** 2).sum()) * scale

    E_obs = inter_energy(G)
    rng = np.random.default_rng(seed + SLOT_AX[s] * 10 + SLOT_AX[t])
    null = np.zeros(n_perm)
    for p in range(n_perm):
        perm = rng.permutation(NCELL)
        Rp = np.moveaxis(
            resf[:, perm, :].reshape([nL] + shape4),
            [sa, ta], [1, 2]).mean(axis=(3, 4))
        null[p] = inter_energy(Rp)
    return E_obs, null


# ------------------------------------------------------------------ gates
def analyze(states, token_lens):
    """Full preregistered analysis on (LAYERS, 378, W) states.
    Grid rows are the first 270 in build order (st-major)."""
    H = states[:, :270, :].reshape(LAYERS, *DIMS, -1)
    W = H.shape[-1]
    m_all = np.zeros((LAYERS, W), np.float32)
    mains_all = {s: np.zeros((LAYERS, DIMS[SLOT_AX[s]], W), np.float32)
                 for s in SLOTS}
    ints_all = {}
    for i in range(4):
        for j in range(i + 1, 4):
            s, t = SLOTS[i], SLOTS[j]
            ints_all[(s, t)] = np.zeros(
                (LAYERS, DIMS[SLOT_AX[s]], DIMS[SLOT_AX[t]], W), np.float32)
    res_all = np.zeros_like(H)
    for L in range(LAYERS):
        m, mains, ints, res = anova_layer(H[L])
        m_all[L] = m
        for s in SLOTS:
            mains_all[s][L] = mains[s]
        for kk, v in ints.items():
            ints_all[kk][L] = v
        res_all[L] = res
    log('anova done (all layers)')

    # ledger at L39 (primary) + descriptive bands
    NCELL = 270
    bands = [('early', range(0, 17)), ('mid', range(17, 30)),
             ('late', range(30, 40))]
    ledger = {}
    for bname, brange in bands + [('all', range(LAYERS))]:
        idx = list(brange)
        tot = float(((H[idx] - m_all[idx][:, None, None, None, None]) ** 2)
                    .sum())
        em = {s: float((mains_all[s][idx] ** 2).sum())
              * (NCELL / DIMS[SLOT_AX[s]]) for s in SLOTS}
        ei = {f'{s}{t}': float((ints_all[(s, t)][idx] ** 2).sum())
              * (NCELL / (DIMS[SLOT_AX[s]] * DIMS[SLOT_AX[t]]))
              for (s, t) in ints_all}
        er = float((res_all[idx] ** 2).sum())
        ssum = sum(em.values()) + sum(ei.values()) + er
        ledger[bname] = dict(total=tot, main=em, inter=ei, res=er,
                             cons_dev=abs(ssum - tot) / (tot + 1e-12))
    cons = ledger['all']['cons_dev']
    assert cons <= 5e-5, f'conservation fail {cons}'
    log(f"ledger cons_dev={cons:.2e}")

    # primary = L39 row
    tot39 = float(((H[L39] - m_all[L39]) ** 2).sum())
    em39 = {s: float((mains_all[s][L39] ** 2).sum())
            * (NCELL / DIMS[SLOT_AX[s]]) for s in SLOTS}
    ei39 = {f'{s}{t}': float((ints_all[(s, t)][L39] ** 2).sum())
            * (NCELL / (DIMS[SLOT_AX[s]] * DIMS[SLOT_AX[t]]))
            for (s, t) in ints_all}
    er39 = float((res_all[L39] ** 2).sum())
    ssum39 = sum(em39.values()) + sum(ei39.values()) + er39
    assert abs(ssum39 - tot39) / tot39 <= 5e-5
    frac_main = {s: em39[s] / tot39 for s in SLOTS}
    frac_int = {k: v / tot39 for k, v in ei39.items()}
    frac_res = er39 / tot39
    log(f"L39 fractions: mains={ {k: round(v, 4) for k, v in frac_main.items()} } "
        f"res={frac_res:.4f}")

    # permutations at L39 for all 6 pairs
    H39 = H[L39:L39 + 1]
    res39 = res_all[L39:L39 + 1]
    perm = {}
    for i in range(4):
        for j in range(i + 1, 4):
            s, t = SLOTS[i], SLOTS[j]
            E_obs, null = perm_null_pair(H39, res39, s, t, N_PERM, SEED)
            q999 = float(np.quantile(null, 0.999))
            key = f'{s}{t}'
            perm[key] = dict(E_obs=E_obs, q999=q999,
                             sig=bool(E_obs > q999),
                             frac=frac_int[key])
            log(f'perm {key}: E_obs={E_obs:.4g} q999={q999:.4g} '
                f'sig={perm[key]["sig"]}')

    # supplementary length-matched 2-state sub-analysis (新鲜/熟透)
    idx2 = [0, 1]  # STATES index: 新鲜的=0, 熟透的=1
    H2 = H[L39][idx2]                               # (2,6,3,5,W)
    m2, mains2, ints2, res2 = anova_layer(H2)
    tot2 = float(((H2 - m2) ** 2).sum())
    em2 = {s: float((mains2[s] ** 2).sum()) * (90 / mains2[s].shape[0])
           for s in SLOTS}
    frac_state_2st = em2['s'] / (tot2 + 1e-12)
    log(f'2-state (3-char) sub-analysis: state frac={frac_state_2st:.4f}')

    # gates
    g_part = ('PART_HIT' if frac_main['p'] >= G_PART_HI else
              'PART_ABSENT' if frac_main['p'] < G_PART_LO else 'PART_SMALL')
    p2_sig = perm['sc']['sig']
    g_state = ('STATE_HIT' if frac_main['s'] >= G_STATE_FRAC and p2_sig
               else 'STATE_ABSENT')
    g_bind = ('BIND_ENTITY_PART' if frac_int['ep'] > frac_int['ec']
              else 'BIND_COLOR_SIDE')
    g_edit = 'EDIT_ADDITIVE' if frac_res < G_EDIT_RES else 'EDIT_GEAR'
    h3 = dict(sig=perm['sp']['sig'], frac=frac_int['sp'],
              E_obs=perm['sp']['E_obs'], q999=perm['sp']['q999'])
    verdict = f'PSLOT_{g_part}_{g_state}_{g_bind}_{g_edit}'
    log(f'VERDICT {verdict}')

    return dict(
        verdict=verdict,
        gates=dict(
            G_PART=dict(label=g_part, frac=frac_main['p'],
                        gate=f'>={G_PART_HI} HIT/<{G_PART_LO} ABSENT'),
            G_STATE=dict(label=g_state, frac=frac_main['s'],
                         p2_sig=p2_sig, frac_state_2state=frac_state_2st,
                         gate=f'>={G_STATE_FRAC} AND sc-perm-q999'),
            G_BIND=dict(label=g_bind, frac_ep=frac_int['ep'],
                        frac_ec=frac_int['ec'],
                        gate='ep > ec -> ENTITY_PART (P1)'),
            G_EDIT=dict(label=g_edit, frac_res=frac_res,
                        gate=f'<{G_EDIT_RES} ADDITIVE (H4)')),
        perm={k: {kk: (bool(vv) if kk == 'sig' else float(vv))
                  for kk, vv in v.items()} for k, v in perm.items()},
        frac_main=frac_main, frac_int=frac_int, frac_res=frac_res,
        ledger=ledger,
        h3_part_state=h3,
        state_len_confound='放久了的=4 chars vs 3; state main effect '
                           'carries +1-char confound; 2-state sub-grid '
                           '(新鲜的/熟透的, both 3 chars) reported as '
                           'corroborative (G-STATE decided on full-grid '
                           'preregistered formula)',
        meta=dict(phase='p4413', seed=SEED, dims=DIMS, slots=SLOTS,
                  entities=ENT6, parts=PARTS, states=STATES,
                  colors=COLORS5, n_perm=N_PERM, primary=f'L{L39}'))


# ------------------------------------------------------------------ stages
def smoke():
    import torch as _t
    rows = build_rows()
    log(f'smoke: {len(rows)} rows defined')
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    material_check(m.tok, rows)
    log('material OK')
    s1 = capture(m, rows[:8], 'smoke_r1', n_layers=3)
    s2 = capture(m, rows[:8], 'smoke_r2', n_layers=3)
    dev = float(np.abs(s1 - s2).max())
    assert dev == 0.0, f'smoke bit-dev fail {dev}'
    log(f'smoke bit-repeat dev={dev} OK')
    lens = [len(m.tok.encode(r[5], add_special_tokens=False)) for r in rows]
    log(f'token lens min={min(lens)} max={max(lens)} '
        f'hist={ {k: lens.count(k) for k in sorted(set(lens))} }')
    del m
    _t.cuda.empty_cache()
    log('smoke PASS')


def main():
    import torch as _t
    t0 = time.time()
    rows = build_rows()
    mod = importlib.import_module('kv_bf_glm9')
    m = mod.Engine()
    material_check(m.tok, rows)
    log('material OK')
    dev0 = ga0(m, rows)
    log(f'G-A0 dev={dev0}')
    lens = [len(m.tok.encode(r[5], add_special_tokens=False)) for r in rows]
    states = capture(m, rows, 'glm')
    np.savez_compressed(os.path.join(RES, 'states_glm.npz'),
                        states=states)
    log(f'states saved {states.shape} ({time.time() - t0:.0f}s)')
    del m
    _t.cuda.empty_cache()

    rep = analyze(states, np.array(lens))
    # per-sentence raw values (margins over colour tokens at L39)
    per = []
    for i, r in enumerate(rows):
        per.append(dict(kind=r[0], state=r[1], ent=r[2], part=r[3],
                        color=r[4], sent=r[5], tok_len=int(lens[i]),
                        h39_norm=round(float(np.linalg.norm(
                            states[L39, i])), 2)))
    rep['per_sentence'] = per
    rep['anchors'] = dict(ga0_dev=dev0)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    save_lines()
    log(f'elapsed={(time.time() - t0) / 60:.1f}min')
    return rep


# ------------------------------------------------------------------ selftest
def selftest():
    rng = np.random.default_rng(13)
    # st1: 4-factor conservation + reconstruction identity (random, f64)
    W = 24
    H = rng.normal(size=(*DIMS, W))
    m, mains, ints, res = anova_layer(H)
    pred = m.copy()
    for s in SLOTS:
        sh = [1, 1, 1, 1, W]
        sh[SLOT_AX[s]] = mains[s].shape[0]
        pred = pred + mains[s].reshape(sh)
    for (s, t), I in ints.items():
        sh = [1, 1, 1, 1, W]
        sh[SLOT_AX[s]] = I.shape[0]
        sh[SLOT_AX[t]] = I.shape[1]
        pred = pred + I.reshape(sh)
    rec = float(np.abs(pred + res - H).max() / np.abs(H).max())
    assert rec <= 1e-6, f'reconstruction fail {rec}'
    tot, em, ei, er = energies(m, mains, ints, res, H)
    rel = abs(sum(em.values()) + sum(ei.values()) + er - tot) / tot
    assert rel <= 1e-6, f'energy conservation fail {rel}'
    log(f'st1 conservation OK (rec={rec:.2e}, rel={rel:.2e})')

    # st2: additive synthetic -> residual ~0
    Hadd = np.zeros((*DIMS, W))
    eff = {s: rng.normal(size=(DIMS[SLOT_AX[s]], W)) for s in SLOTS}
    for a in range(DIMS[0]):
        for b in range(DIMS[1]):
            for c2 in range(DIMS[2]):
                for d in range(DIMS[3]):
                    Hadd[a, b, c2, d] = (eff['s'][a] + eff['e'][b]
                                         + eff['p'][c2] + eff['c'][d])
    m2, mains2, ints2, res2 = anova_layer(Hadd)
    _, em2, ei2, er2 = energies(m2, mains2, ints2, res2, Hadd)
    assert er2 / sum(em2.values()) < 1e-6, er2 / sum(em2.values())
    log('st2 additive residual ~0 OK')

    # st3: perm null on additive data -> not flagged
    E_obs, null = perm_null_pair(Hadd[None], res2[None], 's', 'c',
                                 n_perm=200, seed=99)
    assert E_obs <= 10 * max(null.max(), 1e-300), \
        f'additive flagged: {E_obs} vs {null.max()}'
    log('st3 additive perm OK')

    # st4: strong structured e-p interaction -> flagged
    H4 = Hadd + rng.normal(size=(*DIMS, W)) * 0.01
    a4 = rng.normal(size=DIMS[1])
    b4 = rng.normal(size=DIMS[2])
    pat = np.outer(a4, b4)
    pat = pat - pat.mean() - pat.mean(0, keepdims=True) \
        + pat.mean((0, 1), keepdims=True)
    H4 = H4 + (10.0 * pat)[None, :, :, None, None]
    noise4 = rng.normal(size=(*DIMS, W)) * 0.01
    E4, null4 = perm_null_pair(H4[None], noise4[None], 'e', 'p',
                               n_perm=200, seed=99)
    assert E4 > np.quantile(null4, 0.999), \
        f'strong interaction missed: {E4} vs {np.quantile(null4, .999)}'
    log('st4 strong interaction detected OK')

    # st5: gate branch logic on synthetic fractions
    def g_part(f):
        return ('PART_HIT' if f >= G_PART_HI else
                'PART_ABSENT' if f < G_PART_LO else 'PART_SMALL')
    assert g_part(0.05) == 'PART_HIT'
    assert g_part(0.02) == 'PART_SMALL'
    assert g_part(0.005) == 'PART_ABSENT'
    def g_state(f, sig):
        return ('STATE_HIT' if f >= G_STATE_FRAC and sig
                else 'STATE_ABSENT')
    assert g_state(0.03, True) == 'STATE_HIT'
    assert g_state(0.03, False) == 'STATE_ABSENT'
    assert g_state(0.01, True) == 'STATE_ABSENT'
    def g_bind(ep, ec):
        return 'BIND_ENTITY_PART' if ep > ec else 'BIND_COLOR_SIDE'
    assert g_bind(0.1, 0.05) == 'BIND_ENTITY_PART'
    assert g_bind(0.05, 0.1) == 'BIND_COLOR_SIDE'
    def g_edit(r):
        return 'EDIT_ADDITIVE' if r < G_EDIT_RES else 'EDIT_GEAR'
    assert g_edit(0.1) == 'EDIT_ADDITIVE'
    assert g_edit(0.2) == 'EDIT_GEAR'
    log('st5 gate branches OK')

    # st6: verdict naming all branches
    import re
    pat = re.compile(r'^PSLOT_(PART_HIT|PART_SMALL|PART_ABSENT)_'
                     r'(STATE_HIT|STATE_ABSENT)_'
                     r'(BIND_ENTITY_PART|BIND_COLOR_SIDE)_'
                     r'(EDIT_ADDITIVE|EDIT_GEAR)$')
    for a in ('PART_HIT', 'PART_SMALL', 'PART_ABSENT'):
        for b in ('STATE_HIT', 'STATE_ABSENT'):
            for c2 in ('BIND_ENTITY_PART', 'BIND_COLOR_SIDE'):
                for d in ('EDIT_ADDITIVE', 'EDIT_GEAR'):
                    assert pat.match(f'PSLOT_{a}_{b}_{c2}_{d}')
    log('st6 verdict naming OK')

    # st7: rows structure + TYP18 completeness
    rows = build_rows()
    kinds = {}
    for r in rows:
        kinds[r[0]] = kinds.get(r[0], 0) + 1
    assert kinds == dict(grid=270, nost=90, typ=18), kinds
    cells = set((r[1], r[2], r[3], r[4]) for r in rows if r[0] == 'grid')
    assert len(cells) == 270
    assert len(TYP18) == 18
    # grid cell -> state-major order matches analyze() reshape
    # (st-major, then entity, part, colour: stride 5/15/90)
    k0 = 0
    assert rows[k0][1] == STATES[0] and rows[k0][2] == ENT6[0] \
        and rows[k0][3] == PARTS[0] and rows[k0][4] == COLORS5[0]
    assert rows[1][4] == COLORS5[1]
    assert rows[15][2] == ENT6[1] and rows[15][3] == PARTS[0]
    assert rows[90][1] == STATES[1] and rows[90][2] == ENT6[0]
    assert rows[180][1] == STATES[2]
    log('st7 rows OK')
    log('selftest ALL PASS')
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    a = ap.parse_args()
    dict(selftest=selftest, smoke=smoke, main=main)[a.stage]()
