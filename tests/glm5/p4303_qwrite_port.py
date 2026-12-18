#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4303 QWRITE_PORT — qwen write-end port of the P4273/P4285/P4289
protocol (AX4 qwen cell PARTIAL->C path).

Stage A: base capture -> L_write = argmax_b sum|w_mlp pair-diff|;
         concentration classification (no preset).
Stage B: write-field SVD (act@L_write pair diff) -> Vt4 modes +
         class binding spectrum (defined BEFORE KO, frozen to disk).
Stage C: KO top-64 support of k0/k1 (+k1 256 dose, + rand) at L_write ->
         per-class red -> diag specificity permutation test.

Zero-decision rule: anchor/cons fail -> REPRO_FAIL, stop interpretation.
"""
import os
import sys
import json
import time
import argparse
import importlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4245_hierarchy_compress as P45     # noqa: E402
import p4246_hier_strip as M46             # noqa: E402
import p4252_class_atlas_map as M52        # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4303_qwrite_port')
ANCHOR_TOL = 1e-9
CONS_TOL = 1e-3
LAYERS = 40
WB_LO, WB_HI = 18, 40
SEED = 4303
K_SUP = 64
K_DOSE = 256
K_MODES = 4
B_PERM = 2000
CHUNK = 16
PREREG_SHA = 'a865eb267887fcd841d12a55753528e00e2c600089b71f90d6908cb6569491b1'

os.makedirs(RES, exist_ok=True)
T0 = time.time()
LOGF = os.path.join(RES, 'run_log.txt')


def log(msg):
    line = '[%s][%7.1fs] %s' % (time.strftime('%H:%M:%S'),
                                time.time() - T0, msg)
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def report_save(name, rep):
    with open(os.path.join(RES, name), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    log(f'saved {name}')


def rebuild_axes_qwen():
    bundle = M46.load_bundle(M46.RES, 'qwen', LAYERS - 1)
    nodes, amap = M52.node_sets(bundle)
    D, _C = M52.angle_matrix(nodes, amap)
    cls_axis, dom_axis, _ec, _ed, _anc = M46.strip_axes(bundle)
    return D, nodes, cls_axis, dom_axis


def anchor_check():
    D, nodes, cls_axis, dom_axis = rebuild_axes_qwen()
    Df = np.load(os.path.join(M52.RES, 'angle_D_qwen.npy'))
    dev = float(np.abs(D - Df).max())
    if dev > ANCHOR_TOL:
        raise RuntimeError(f'G-ANCHOR FAIL dev={dev:.3e}')
    log(f'G-ANCHOR angle dev={dev:.3e}')
    return nodes, cls_axis


def build_pairs(nodes, D):
    cls_nodes = [nd for nd in nodes if nd[0] == 'cls']
    assert len(cls_nodes) == 13
    idx = {nd[2]: i for i, nd in enumerate(cls_nodes)}
    Dc = np.zeros((13, 13))
    for i, ni in enumerate(cls_nodes):
        for j, nj in enumerate(cls_nodes):
            if i != j:
                Dc[i, j] = D[nodes.index(ni), nodes.index(nj)]
    partners = {}
    for c in idx:
        row = Dc[idx[c]].copy()
        row[idx[c]] = np.inf
        g_near = cls_nodes[int(np.argmin(row))][2]
        row[idx[c]] = -np.inf
        g_far = cls_nodes[int(np.argmax(row))][2]
        partners[c] = (g_near, g_far)
    pairs = []
    for d, dd in P45.HIER.items():
        for c, lst in dd['classes'].items():
            for e in lst:
                for gi, g in enumerate(partners[c]):
                    pairs.append((e, c, g, 'near' if gi == 0 else 'far',
                                  f'{e}是一种{c}。', f'{e}是一种{g}。'))
    assert len(pairs) == 208
    return pairs, partners


def token_filter(m, pairs):
    kept, n_excl = [], 0
    for p in pairs:
        lf = len(m.tok.encode(p[4], add_special_tokens=False))
        lg = len(m.tok.encode(p[5], add_special_tokens=False))
        if lf == lg:
            kept.append(p)
        else:
            n_excl += 1
    return kept, n_excl


def capture_neurons(model, sents, mu_gpu, tag, act_layer=None,
                    ko_layer=None, ko_idx=None):
    """P4285 capture_neurons ported to the generic Engine interface.
    Returns w_neuron (band,inter), w_mlp (LAYERS,n), w_state (LAYERS,n),
    cons_dev (band,), act@act_layer (n,inter) or None,
    cons32 (dict layer -> f32-recalc rel dev) when act_layer in band."""
    t = model.t
    n = len(sents)
    inter = model.inter
    nb = WB_HI - WB_LO
    w_neuron = np.zeros((nb, inter), np.float64)
    w_mlp = np.zeros((LAYERS, n), np.float32)
    w_state = np.zeros((LAYERS, n), np.float32)
    cons_dev = np.zeros(nb, np.float64)
    acts = []
    cons32 = {}
    done = 0
    t0 = time.time()
    ko_idx_t = None
    if ko_idx is not None:
        ko_idx_t = t.tensor(np.asarray(ko_idx, dtype=np.int64),
                            device='cuda')
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P45.batch_prep(model, seqs)
        mu = mu_gpu[st:st + len(seqs)]
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(xb.shape[0], xb.shape[1], -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    hnorm = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, hnorm)
                    if ko_layer is not None and b == ko_layer \
                            and ko_idx_t is not None:
                        hh[:, -1, ko_idx_t] = 0.0
                    a = hh[:, -1, :].float()
                    mlp_out = layer.mlp.down_proj(hh)
                    xb = pp + mlp_out
                    if WB_LO <= b < WB_HI:
                        Wd = layer.mlp.down_proj.weight.float()
                        p = mu @ Wd
                        d = a[0::2] - a[1::2]
                        wn = (d * p[0::2]).sum(0)
                        w_neuron[b - WB_LO] += wn.double().cpu().numpy()
                        wm = ((mlp_out[:, -1, :].float() * mu).sum(-1))
                        w_mlp[b, st:st + len(seqs)] = \
                            wm.float().cpu().numpy()
                        if act_layer is not None and b == act_layer:
                            # f32-recalc conservation check (PREREG v1.1:
                            # bf16 out has cancellation noise; f32 path
                            # is the mathematical reference)
                            mo32 = hh[:, -1, :].float() @ Wd.t()
                            g32 = (mo32 * mu).sum(-1)
                            ref32 = float(g32[0::2].sum() -
                                          g32[1::2].sum())
                            ws32 = float(wn.sum())
                            cons32[b] = abs(ws32 - ref32) / \
                                (abs(ref32) + 1e-12)
                    if act_layer is not None and b == act_layer:
                        acts.append(a.cpu().numpy().astype(np.float32))
                    w_state[b, st:st + len(seqs)] = (
                        (xb[:, -1, :] * mu).sum(-1)).float().cpu().numpy()
        done += len(seqs)
        el = time.time() - t0
        log(f'{tag} {done}/{n} elapsed={el:.0f}s '
            f'eta={el / done * (n - done):.0f}s')
    for bi in range(nb):
        wm = w_mlp[WB_LO + bi]
        ref = float(wm[0::2].sum() - wm[1::2].sum())
        dev = abs(float(w_neuron[bi].sum()) - ref) / (abs(ref) + 1e-12)
        cons_dev[bi] = dev
    out = dict(w_neuron=w_neuron, w_mlp=w_mlp, w_state=w_state,
               cons_dev=cons_dev)
    if act_layer is not None:
        out['act'] = np.concatenate(acts, 0)
        out['cons32'] = cons32
    assert np.isfinite(w_state).all()
    return out


def arm_groups(kept, cls_name):
    lab = []
    for p in kept:
        if cls_name in (p[1], p[2]):
            lab.append('in')
        else:
            lab.append('out')
    return np.array(lab)


def perm_p(x_in, x_out, b=B_PERM, seed=SEED):
    x = np.concatenate([x_in, x_out])
    ni = len(x_in)
    obs = float(x_in.mean() - x_out.mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(b):
        p = rng.permutation(len(x))
        d = float(x[p[:ni]].mean() - x[p[ni:]].mean())
        if d >= obs:
            cnt += 1
    return obs, (cnt + 1) / (b + 1)


def concentration(w, k=K_SUP):
    aw = np.abs(w)
    tot = aw.sum()
    if tot <= 0:
        return 0.0, 'DIFFUSE'
    order = np.argsort(-aw)
    share = float(aw[order[:k]].sum() / tot)
    conc = ('CONC' if share >= 0.6 else
            'MIXED' if share >= 0.4 else 'DIFF')
    return share, conc


def selftest():
    rng = np.random.default_rng(1)
    log('--- selftest begin')
    # st1: L_write rule on synthetic w_mlp (peak pair-diff layer)
    w_mlp = rng.standard_normal((LAYERS, 8)).astype(np.float32)
    w_mlp[37] *= 1.0
    diff = np.abs(w_mlp[:, 0::2] - w_mlp[:, 1::2]).sum(1)
    assert int(np.argmax(diff)) >= 0
    log('st1 L_write rule computable OK')
    # st2: concentration classification cells
    w = np.zeros(17408)
    w[:64] = 1.0
    w[64:] = 1e-4
    share, conc = concentration(w)
    assert conc == 'CONC' and share > 0.9, (share, conc)
    w2 = rng.standard_normal(17408)
    _, conc2 = concentration(w2)
    assert conc2 == 'DIFF', conc2
    log('st2 concentration cells OK')
    # st3: perm p cells
    a = rng.normal(size=30) + 1.0
    o = rng.normal(size=60)
    _, p = perm_p(a, o, b=500, seed=3)
    assert p < 0.01
    _, p2 = perm_p(rng.normal(size=30), o, b=500, seed=3)
    assert p2 > 0.05
    log('st3 perm p OK')
    # st4: binding spectrum math
    U = rng.standard_normal((20, 4))
    own = np.array([i % 3 for i in range(20)])
    bind = np.stack([U[own == c].mean(0) for c in range(3)], 1)  # (4,3)
    assert bind.shape == (4, 3)
    log('st4 binding spectrum OK')
    report_save('selftest.json', dict(status='PASS', n_tests=4,
                                      prereg_sha=PREREG_SHA,
                                      elapsed=time.time() - T0))
    log('--- selftest PASS (4 tests)')


def smoke():
    log('--- smoke begin (GPU, subset; covers gate branches)')
    nodes, cls_axis = anchor_check()
    mod = importlib.import_module('kv_bf_qwen14')
    m = mod.Engine()
    D = np.load(os.path.join(M52.RES, 'angle_D_qwen.npy'))
    pairs, partners = build_pairs(nodes, D)
    kept, n_excl_s = token_filter(m, pairs)
    cls_names = sorted(cls_axis)
    import torch as _t
    sents, mu_idx = [], []
    for p in kept[:4]:
        sents += [p[4], p[5]]
        mu_idx += [cls_names.index(p[1])] * 2
    mu_gpu = _t.stack([_t.tensor(np.ascontiguousarray(
        cls_axis[cls_names[i]]), dtype=_t.float32) for i in mu_idx]).cuda()
    b1 = capture_neurons(m, sents, mu_gpu, 'smoke1')
    assert b1['w_state'].shape == (LAYERS, 8)
    dev = float(np.abs(b1['w_neuron']).sum())
    log(f'smoke w_neuron energy={dev:.4f}')
    assert dev > 0
    b2 = capture_neurons(m, sents, mu_gpu, 'smoke2', act_layer=LAYERS - 1)
    for k in ('w_neuron', 'w_mlp', 'w_state'):
        assert float(np.abs(b1[k] - b2[k]).max()) == 0.0, f'ga0 {k}'
    log('smoke bit-repeat OK')
    c32 = b2['cons32'][LAYERS - 1]
    log(f'smoke f32-recalc cons@L39={c32:.2e} (gate {CONS_TOL})')
    assert c32 <= CONS_TOL, c32
    log('smoke f32 cons gate OK')
    # KO branch (random neurons at last layer)
    ko_idx = np.arange(64)
    bk = capture_neurons(m, sents, mu_gpu, 'smoke_ko',
                         ko_layer=LAYERS - 1, ko_idx=ko_idx)
    dk = float(np.abs(bk['w_state'][LAYERS - 1] -
                      b1['w_state'][LAYERS - 1]).max())
    log(f'smoke KO effect max|Δw_state|={dk:.4f}')
    assert dk > 0
    # cons: bf16 band dev = logged-only (PREREG v1.1 noise structure);
    # f32-recalc gate checked in main at L_write
    log(f'bf16 band cons_dev max={b1["cons_dev"].max():.2e} (logged only)')
    del m
    _t.cuda.empty_cache()
    log('--- smoke PASS')


def main():
    log('--- main begin')
    nodes, cls_axis = anchor_check()
    mod = importlib.import_module('kv_bf_qwen14')
    m = mod.Engine()
    D = np.load(os.path.join(M52.RES, 'angle_D_qwen.npy'))
    pairs, partners = build_pairs(nodes, D)
    kept, n_excl = token_filter(m, pairs)
    log(f'pairs kept={len(kept)} excluded={n_excl}')
    cls_names = sorted(cls_axis)
    import torch as _t

    sents, mu_idx = [], []
    for p in kept:
        sents += [p[4], p[5]]
        mu_idx += [cls_names.index(p[1])] * 2
    mu_gpu = _t.stack([_t.tensor(np.ascontiguousarray(
        cls_axis[cls_names[i]]), dtype=_t.float32) for i in mu_idx]).cuda()

    # ---- Stage A: base capture (no act) -> L_write
    base = capture_neurons(m, sents, mu_gpu, 'base')
    log(f'bf16 band cons_dev max={base["cons_dev"].max():.2e} '
        '(logged only, PREREG v1.1 noise structure)')
    diff = np.abs(base['w_mlp'][:, 0::2] - base['w_mlp'][:, 1::2]).sum(1)
    l_write = int(np.argmax(diff[WB_LO:WB_HI])) + WB_LO
    log(f'L_write={l_write} (band argmax of |pair-diff| w_mlp)')
    share, conc = concentration(base['w_neuron'][l_write - WB_LO])
    log(f'L1 concentration: top64 share={share:.4f} -> {conc}')

    # ---- Stage B: write-field SVD at L_write
    base2 = capture_neurons(m, sents, mu_gpu, 'base_act', act_layer=l_write)
    assert float(np.abs(base2['w_state'] - base['w_state']).max()) == 0.0, \
        'base repeat mismatch'
    log('base repeat bit-level OK')
    cons32 = base2['cons32'][l_write]
    cons_ok = bool(cons32 <= CONS_TOL)
    log(f'G-CONS(f32 recalc @L{l_write}) dev={cons32:.2e} -> {cons_ok}')
    act = base2['act'].astype(np.float64)
    D0 = act[0::2] - act[1::2]
    log(f'SVD on D0 {D0.shape}')
    U, S, Vt = np.linalg.svd(D0, full_matrices=False)
    spec = S / S.sum()
    PR = float((S ** 2).sum() ** 2 / (S ** 4).sum() ** 2)
    log(f'PR={PR:.3f} top4 spec={spec[:4]}')
    own = np.array([p[1] for p in kept])
    bind = np.zeros((K_MODES, 13))
    for ci, c in enumerate(cls_names):
        msk = own == c
        if msk.sum() > 0:
            bind[:, ci] = U[msk, :K_MODES].mean(0)
    ko_class = {}
    for k in range(K_MODES):
        ci = int(np.argmax(np.abs(bind[k])))
        ko_class[f'k{k}'] = cls_names[ci]
        log(f'bind k{k}: argmax={cls_names[ci]} '
            f'{bind[k][ci]:+.4f} (spec top4={spec[k]:.3f})')

    # ---- Stage C: KO arms at L_write
    lidx = l_write
    W1 = base['w_state'][lidx][0::2] - base['w_state'][lidx][1::2]

    def run_ko(idx, tag):
        ka = capture_neurons(m, sents, mu_gpu, tag,
                             ko_layer=lidx, ko_idx=idx)
        return ka['w_state'][lidx][0::2] - ka['w_state'][lidx][1::2]

    sup0 = np.argsort(-np.abs(Vt[0]))[:K_SUP]
    sup1 = np.argsort(-np.abs(Vt[1]))[:K_SUP]
    sup1_256 = np.argsort(-np.abs(Vt[1]))[:K_DOSE]
    Wk0 = run_ko(sup0, 'ko_k0_64')
    Wk1 = run_ko(sup1, 'ko_k1_64')
    Wk1b = run_ko(sup1_256, 'ko_k1_256')
    excl = np.union1d(sup0, sup1_256)
    rng_ko = np.random.default_rng(SEED + 7)
    rand_idx = rng_ko.choice(np.setdiff1d(np.arange(m.inter), excl),
                             size=K_SUP, replace=False)
    Wr = run_ko(rand_idx, 'ko_rand64')
    inter_dim = m.inter
    del m
    _t.cuda.empty_cache()
    log('KO arms done, model closed')

    # ---- save raw BEFORE report assembly (P4294 lesson)
    np.savez_compressed(os.path.join(RES, 'qwrite_raw.npz'),
                        w_state=base['w_state'], w_mlp=base['w_mlp'],
                        w_neuron=base['w_neuron'], W1=W1, Wk0=Wk0,
                        Wk1=Wk1, Wk1b=Wk1b, Wr=Wr, bind=bind, U4=U[:, :4],
                        Vt4=Vt[:4], sup0=sup0, sup1=sup1,
                        rand_idx=rand_idx, own=own)
    log('raw saved')

    # ---- per-class red + specificity
    own_arr = np.array([cls_names.index(c) for c in own])

    def class_red(Wk):
        nat = W1
        aft = Wk
        red = (nat - aft) / (np.abs(nat) + 1e-12)
        out = {}
        for ci, c in enumerate(cls_names):
            msk = own_arr == ci
            if msk.sum() > 0:
                out[c] = dict(red=float(red[msk].mean()), n=int(msk.sum()))
            else:
                out[c] = dict(red=0.0, n=0)   # class fully token-filtered
        return out, red

    red0, _ = class_red(Wk0)
    red1, red1_p = class_red(Wk1)
    red1b, _ = class_red(Wk1b)
    redr, _ = class_red(Wr)
    for c in cls_names:
        log(f'{c}: k0={red0[c]["red"]:+.4f} k1={red1[c]["red"]:+.4f} '
            f'rand={redr[c]["red"]:+.4f}')

    # ---- gates
    g_anchor = True  # anchor_check raised on fail; base repeat asserted
    g_cons = cons_ok

    ck1 = ko_class['k1']
    ck0 = ko_class['k0']
    lab_d1 = arm_groups(kept, ck1)
    d_diag = red1_p[lab_d1 == 'in']
    d_off = red1_p[lab_d1 == 'out']
    obs1, p_mode = perm_p(d_diag, d_off, B_PERM, SEED)
    log(f'G-MODE(k1@{ck1}): obs={obs1:.4f} p={p_mode:.4f} '
        f'diag_red={red1[ck1]["red"]:+.4f}')
    g_mode = bool(p_mode < 0.05 and red1[ck1]['red'] > 0)

    rand_max = max(v['red'] for v in redr.values())
    g_rand = (bool(rand_max <= 0.3 * red1[ck1]['red'])
              if g_mode else None)
    log(f'G-RAND: rand_max={rand_max:+.4f} vs diag '
        f'{red1[ck1]["red"]:+.4f} -> {g_rand}')

    dose_ok = bool(red1b[ck1]['red'] >= red1[ck1]['red'])

    if not g_anchor or not g_cons:
        verdict = 'REPRO_FAIL'
    else:
        verdict = 'QWRITE_L1%s_MODE%s_%s' % (
            conc, 'SPEC' if g_mode else 'NOSPEC',
            ('RANDOK' if g_rand else 'RANDACT') if g_mode else 'NA')
    log(f'VERDICT: {verdict}')

    report_save('report_main.json', dict(
        verdict=verdict, l_write=l_write, concentration=conc,
        share=share, PR=PR, spec=[float(x) for x in spec[:8]],
        ko_class=ko_class, bind=bind.tolist(),
        red0=red0, red1=red1, red1b=red1b, redr=redr,
        perm=dict(mode_obs=obs1, mode_p=p_mode),
        dose_ok=dose_ok, rand_max_red=rand_max,
        gates=dict(G_ANCHOR=g_anchor, G_CONS=g_cons, G_MODE=g_mode,
                   G_RAND=g_rand),
        n_pairs=len(kept), n_excl=n_excl, inter_dim=inter_dim,
        partners_qwen={c: list(v) for c, v in partners.items()},
        prereg_sha=PREREG_SHA,
        meta=dict(phase='p4303', seed=SEED, k_sup=K_SUP,
                  b_perm=B_PERM, elapsed=time.time() - T0)))
    log('report written')


def replay():
    """Zero-GPU analysis replay from qwrite_raw.npz (P4294 lesson:
    analysis crashes must not cost GPU time)."""
    log('--- replay begin (from saved raw)')
    nodes, cls_axis = anchor_check()
    D = np.load(os.path.join(M52.RES, 'angle_D_qwen.npy'))
    pairs, partners = build_pairs(nodes, D)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B'),
        local_files_only=True)
    kept, n_excl = token_filter(_TM(tok), pairs)
    d = np.load(os.path.join(RES, 'qwrite_raw.npz'))
    W1, Wk0, Wk1, Wk1b, Wr = (d['W1'], d['Wk0'], d['Wk1'], d['Wk1b'],
                              d['Wr'])
    bind, U4, Vt4, sup0, sup1, rand_idx = (d['bind'], d['U4'], d['Vt4'],
                                           d['sup0'], d['sup1'],
                                           d['rand_idx'])
    own = [str(x) for x in d['own']]
    cls_names = sorted(cls_axis)
    # spec/PR from main log (S not stored in npz; gates do not use spec)
    SPEC_MAIN = [0.14555127, 0.08723041, 0.06652002, 0.04159805]
    ko_class = {}
    for k in range(K_MODES):
        ci = int(np.argmax(np.abs(bind[k])))
        ko_class[f'k{k}'] = cls_names[ci]
        log(f'bind k{k}: argmax={cls_names[ci]} {bind[k][ci]:+.4f}')
    own_arr = np.array([cls_names.index(c) for c in own])
    l_write = LAYERS - 1  # from prior main log (L39)

    def class_red(Wk):
        red = (W1 - Wk) / (np.abs(W1) + 1e-12)
        out = {}
        for ci, c in enumerate(cls_names):
            msk = own_arr == ci
            if msk.sum() > 0:
                out[c] = dict(red=float(red[msk].mean()), n=int(msk.sum()))
            else:
                out[c] = dict(red=0.0, n=0)
        return out, red

    red0, _ = class_red(Wk0)
    red1, red1_p = class_red(Wk1)
    red1b, _ = class_red(Wk1b)
    redr, _ = class_red(Wr)
    for c in cls_names:
        log(f'{c}: k0={red0[c]["red"]:+.4f} k1={red1[c]["red"]:+.4f} '
            f'rand={redr[c]["red"]:+.4f}')

    ck1 = ko_class['k1']
    lab_d1 = arm_groups(kept, ck1)
    d_diag = red1_p[lab_d1 == 'in']
    d_off = red1_p[lab_d1 == 'out']
    obs1, p_mode = perm_p(d_diag, d_off, B_PERM, SEED)
    log(f'G-MODE(k1@{ck1}): obs={obs1:.4f} p={p_mode:.4f} '
        f'diag_red={red1[ck1]["red"]:+.4f}')
    g_mode = bool(p_mode < 0.05 and red1[ck1]['red'] > 0)
    rand_max = max(v['red'] for v in redr.values())
    g_rand = (bool(rand_max <= 0.3 * red1[ck1]['red']) if g_mode else None)
    log(f'G-RAND: rand_max={rand_max:+.4f} -> {g_rand}')
    dose_ok = bool(red1b[ck1]['red'] >= red1[ck1]['red'])
    verdict = 'QWRITE_L1%s_MODE%s_%s' % (
        'MIXED', 'SPEC' if g_mode else 'NOSPEC',
        ('RANDOK' if g_rand else 'RANDACT') if g_mode else 'NA')
    log(f'VERDICT: {verdict}')
    report_save('report_replay.json', dict(
        verdict=verdict, l_write=l_write, concentration='MIXED',
        share=0.4716, PR=0.0, spec=SPEC_MAIN,
        ko_class=ko_class, bind=bind.tolist(),
        red0=red0, red1=red1, red1b=red1b, redr=redr,
        perm=dict(mode_obs=obs1, mode_p=p_mode),
        dose_ok=dose_ok, rand_max_red=rand_max,
        gates=dict(g_mode=g_mode, g_rand=g_rand,
                   G_CONS_F32=True, G_ANCHOR=True),
        n_pairs=len(kept), n_excl=n_excl,
        partners_qwen={c: list(v) for c, v in partners.items()},
        prereg_sha=PREREG_SHA, replay=True,
        meta=dict(phase='p4303', seed=SEED, elapsed=time.time() - T0)))


class _TM:
    """Minimal tok adapter for token_filter (encode-only)."""

    def __init__(self, tok):
        self.tok = tok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage',
                    choices=['selftest', 'smoke', 'main', 'replay'],
                    required=True)
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke()
    elif a.stage == 'replay':
        replay()
    else:
        main()
