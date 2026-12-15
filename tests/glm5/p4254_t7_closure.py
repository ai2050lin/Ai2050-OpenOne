"""P4254: T7 closure - gemma differential channel CLEAN test (P4081
protocol port) + within-class permutation holdout sentence-family
replication (P4112 protocol decomposition by template T1/T2/T3).

Zero GPU: all inputs are frozen state archives (p4020/p4023) + frozen
machinery (P4106 z machine seed 4106, P4112 within_class_perm/load_head,
P4081 differential protocol). Gates per PREREG_v1.md.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5')]

import p4070_entitycirc as P70        # noqa: E402  (entity_vocab)
import p4065_driftsem as P65          # noqa: E402  (p4020 material)
import p4075_lexstate as P75          # noqa: E402  (state_z, N_RAND=2000)
import p4112_t15refine as P4112       # noqa: E402  (load_head, wc_perm)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4254_t7_closure')
N_PERM = 400
GATE_P = 0.01
GATE_NHIT = 3
SEED = 4254
DIFF_L = (30, 31, 32, 33)
DIFF_GATE_Z = 2.0
TEMPLATES = ('T1', 'T2', 'T3')
DEEP = {'glm9': list(range(26, 39)),
        'qwen14': list(range(26, 39)),
        'gemma4': list(range(24, 34))}
MODELS = [('glm9', 'p4020_cone_src/states_all_layers.npy',
           os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')),
          ('qwen14', 'p4023_xmodel_frame/states_qwen14.npy',
           os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')),
          ('gemma4', 'p4023_xmodel_frame/states_gemma4.npy',
           os.path.join(ROOT, 'models', 'hf', 'gemma-3-4b-it'))]


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def rmsnorm(h, w, eps):
    h = np.asarray(h, dtype=np.float64)
    rms = np.sqrt((h * h).mean(axis=-1, keepdims=True) + eps)
    return h / rms * w


def material():
    D = P65.load_inputs()
    keys = D['keys']
    ents = sorted({k.split('|')[1] for k in keys})
    e2c = D['e2c']
    cls_of = [e2c[k.split('|')[1]] for k in keys]
    ent_of = [keys[i].split('|')[1] for i in range(len(keys))]
    return D, keys, ents, cls_of, ent_of


# ---------------- Part A: gemma differential channel ----------------

def gemma_diff(st, keys, ents, ent_of):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        MODELS[2][2], trust_remote_code=True)
    wids = P70.entity_vocab(tok, ents)
    Wsets = [wids[e] for e in ents]
    W, nw, eps = P4112.load_head(MODELS[2][2])
    V = W.shape[0]
    idx = {k: i for i, k in enumerate(keys)}
    pairs = {}  # template -> {(ent): (isa_row, base_row)}
    for k in keys:
        head, e = k.split('|')[:2]
        t, cond = head[:2], head[2:]
        d = pairs.setdefault(t, {})
        r = d.setdefault(e, [None, None])
        r[0 if cond == 'ISA' else 1] = idx[k]
    for t in TEMPLATES:
        pairs[t] = [tuple(pairs[t][e]) for e in ents]
    # null precompute once (P4106 machine: RNG_SEED=4106, N_RAND=2000)
    rng = np.random.default_rng(4106)
    R = rng.standard_normal((P75.N_RAND, W.shape[1]))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    Un = (R @ W.T).astype(np.float32)
    om = np.argsort(Un, axis=1)
    rm = np.empty(Un.shape, dtype=np.int32)
    np.put_along_axis(rm, om, np.arange(V, dtype=np.int32)[None, :], axis=1)
    del Un, om
    g_pn = np.stack([rm[:, ids].mean(axis=1).astype(np.float64) / V
                     for ids in Wsets], axis=1)
    del rm
    mu, sd = g_pn.mean(axis=0), g_pn.std(axis=0) + 1e-12
    zc_re, diff = {}, {}
    for L in range(st.shape[0]):
        h = np.asarray(st[L], dtype=np.float64)
        hn = rmsnorm(h, nw, 1e-6)
        hn = hn / np.maximum(np.linalg.norm(hn, axis=1, keepdims=True),
                             1e-12)
        U = (hn.astype(np.float32) @ W.T).astype(np.float32)
        # anchor (P4106 machine: per entity med over its 6 rows)
        zs2 = []
        for ei, e in enumerate(ents):
            ids_e = Wsets[ei]
            zz = []
            for i in range(len(keys)):
                if ent_of[i] != e:
                    continue
                lg = U[i]
                po = float(np.mean([(lg < lg[t_]).sum()
                                    for t_ in ids_e])) / V
                zz.append((po - mu[ei]) / sd[ei])
            zs2.append(float(np.median(zz)))
        zc_re[L] = float(np.median(zs2))
        if L in DIFF_L:
            for ti, t in enumerate(TEMPLATES):
                isa = np.stack([st[L, i] for i, _ in pairs[t]])
                base = np.stack([st[L, b] for _, b in pairs[t]])
                ops = isa.astype(np.float64) - base.astype(np.float64)
                on = rmsnorm(ops, nw, 1e-6)
                on = on / np.maximum(np.linalg.norm(on, axis=1,
                                                    keepdims=True), 1e-12)
                r2 = np.random.default_rng(SEED + L * 10 + ti)
                z_own = P75.state_z(on, W, Wsets, r2)
                diff[f'L{L}_{t}'] = dict(z_med=float(np.median(z_own)),
                                         z_max=float(np.max(z_own)),
                                         z_mean=float(np.mean(z_own)))
            log(f'L{L}: anchor z={zc_re[L]:.4f} '
                + ' '.join(f'{t}={diff[f"L{L}_{t}"]["z_med"]:.2f}'
                           for t in TEMPLATES))
        else:
            log(f'L{L}: anchor z={zc_re[L]:.4f}')
        del U
    return zc_re, diff


def part_a(st):
    D, keys, ents, cls_of, ent_of = material()
    zc_re, diff = gemma_diff(st, keys, ents, ent_of)
    with open(os.path.join(ROOT, 'tests/glm5/result/p4110_vocabfix/'
                           'report_main.json'), encoding='utf-8') as fh:
        zc_fr = json.load(fh)['gemma4']['curve_z']
    devs = {L: abs(zc_re[L] - zc_fr[str(L)]) for L in zc_re}
    max_dev = max(devs.values())
    g_a1 = max_dev < 0.10
    g_d1 = all(v['z_med'] < DIFF_GATE_Z for v in diff.values())
    return dict(anchor=dict(max_dev=round(max_dev, 4), pass_=bool(g_a1),
                            worst_layer=max(devs, key=devs.get), ref='p4110_curve_z'),
                diff={k: {kk: round(vv, 4) for kk, vv in v.items()}
                      for k, v in diff.items()},
                g_a1=bool(g_a1), g_d1g=bool(g_d1))


# ---------------- Part B: per-template within-class perm ----------------

def part_b():
    out = {}
    for name, st_rel, tok_dir in MODELS:
        st = np.load(os.path.join(ROOT, 'tests/glm5/result', st_rel),
                     mmap_mode='r')
        D, keys, ents, cls_of, ent_of = material()
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
        wids = P70.entity_vocab(tok, ents)
        elists = [wids[e] for e in ents]
        W, nw, eps = P4112.load_head(tok_dir)
        Vh = W.shape[0]
        e2c = D['e2c']
        nl = st.shape[0]
        deep = DEEP[name]
        hits = {t: [] for t in TEMPLATES}
        detail = {}
        for L in deep:
            h = np.asarray(st[L], dtype=np.float64)
            hn = rmsnorm(h, nw, eps)
            hn = hn / np.maximum(np.linalg.norm(hn, axis=1,
                                                keepdims=True), 1e-12)
            rk = P4112.rank_of((hn.astype(np.float32) @ W.T)
                               .astype(np.float32))
            P = np.zeros((len(keys), len(elists)))
            for e, ids in enumerate(elists):
                P[:, e] = rk[:, ids].mean(axis=1) / Vh
            del rk
            ent_ix = np.array([ents.index(e) for e in ent_of])
            for t in TEMPLATES:
                rows = [i for i, k in enumerate(keys)
                        if k.split('|')[0][:2] == t]
                r = P4112.within_class_perm(P[rows],
                                            ent_ix[rows],
                                            [cls_of[i] for i in rows],
                                            n_perm=N_PERM,
                                            seed=SEED + L)
                detail[f'L{L}_{t}'] = dict(
                    p=r['p'], med_delta=round(r['med_delta'], 5),
                    perm_z=round(r['perm_z'], 3))
                if r['p'] < GATE_P and r['med_delta'] > 0:
                    hits[t].append(L)
            log(f'[{name}] L{L}: '
                + ' '.join(f'{t}(p={detail[f"L{L}_{t}"]["p"]:.3f},'
                           f'd={detail[f"L{L}_{t}"]["med_delta"]:.3f})'
                           for t in TEMPLATES))
        out[name] = dict(hits={t: hits[t] for t in TEMPLATES},
                         n_deep=len(deep), detail=detail)
        log(f'[{name}] SUMMARY hits T1={len(hits["T1"])} '
            f'T2={len(hits["T2"])} T3={len(hits["T3"])} / {len(deep)}')
    return out


def main():
    t0 = time.time()
    os.makedirs(RES, exist_ok=True)
    # raw first (P4239 discipline): part A then part B, save, then verdict
    st_g = np.load(os.path.join(ROOT, 'tests/glm5/result',
                                'p4023_xmodel_frame/states_gemma4.npy'),
                   mmap_mode='r')
    log('Part A begin (gemma differential, offline)')
    pa_cache = os.path.join(RES, 'raw_part_a.json')
    if os.path.exists(pa_cache):
        pa = json.load(open(pa_cache, encoding='utf-8'))
        log('Part A loaded from cache')
    else:
        pa = part_a(st_g)
    log(f'Part A done: G-A1={pa["g_a1"]} G-D1g={pa["g_d1g"]} '
        f'({time.time() - t0:.0f}s)')
    with open(pa_cache, 'w', encoding='utf-8') as fh:
        json.dump(pa, fh, ensure_ascii=False, indent=1)
    log('Part B begin (per-template within-class perm)')
    pb = part_b()
    log(f'Part B done ({time.time() - t0:.0f}s)')
    with open(os.path.join(RES, 'raw_parts.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(dict(part_a=pa, part_b=pb), fh, ensure_ascii=False,
                  indent=1)
    # verdict
    g_b1 = len(pb['glm9']['hits']['T3']) >= GATE_NHIT
    g_b2 = len(pb['qwen14']['hits']['T3']) >= GATE_NHIT
    rep = dict(meta=dict(phase=4254, n_perm=N_PERM, gate_p=GATE_P,
                         gate_nhit=GATE_NHIT, diff_layers=list(DIFF_L),
                         t_start=time.strftime('%Y-%m-%d %H:%M:%S')),
               part_a=pa, part_b=pb,
               gates=dict(g_a1=pa['g_a1'], g_d1g=pa['g_d1g'],
                          g_b1=bool(g_b1), g_b2=bool(g_b2)))
    if not pa['g_a1']:
        rep['verdict'] = 'ANCHOR_FAIL_ABORT'
    elif not pa['g_d1g']:
        rep['verdict'] = 'T7_PARTIAL_GEMMA_DIFF_LEAKS'
    elif g_b1 and g_b2:
        rep['verdict'] = 'T7_CLOSED_ALLCLEAN_HOLDOUT_SURVIVES'
    else:
        rep['verdict'] = 'T7_CLOSED_WITH_REFRAME_HOLDOUT_FAIL'
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    log(f'VERDICT: {rep["verdict"]} elapsed={time.time() - t0:.0f}s')


def selftest():
    log('selftest begin')
    rng = np.random.default_rng(99)
    # rmsnorm: unit variance rows scaled by w
    h = rng.standard_normal((5, 16))
    w = np.abs(rng.standard_normal(16)) + 0.5
    hn = rmsnorm(h, w, 1e-6)
    assert np.allclose(((hn / w) ** 2).mean(axis=-1), 1.0, atol=1e-6)
    # within_class_perm: planted entity signal -> p small; noise -> p large
    n_e, n_rep = 6, 6          # 6 entities x 6 rows (2 cond x 3 tpl analog)
    ent = np.repeat(np.arange(n_e), n_rep)
    cls = [0] * n_e * n_rep    # single class block
    P_sig = rng.standard_normal((n_e * n_rep, n_e)) * 0.1
    P_sig[np.arange(n_e * n_rep), ent] += 1.0
    r_sig = P4112.within_class_perm(P_sig, ent, cls, n_perm=100, seed=1)
    r_noise = P4112.within_class_perm(
        rng.standard_normal((n_e * n_rep, n_e)) * 0.1, ent, cls,
        n_perm=100, seed=1)
    assert r_sig['p'] < 0.01 and r_sig['med_delta'] > 0, r_sig
    assert r_noise['p'] > 0.2, r_noise
    # state_z: block-structured vocab; own-entity direction reads high z
    V, H = 500, 32
    rng2 = np.random.default_rng(7)
    base0 = rng2.standard_normal(H)
    base1 = rng2.standard_normal(H)
    base0 /= np.linalg.norm(base0)
    base1 -= (base1 @ base0) * base0
    base1 /= np.linalg.norm(base1)
    W32 = rng2.standard_normal((V, H)).astype(np.float32) * 0.1
    ids0 = list(range(3))
    ids1 = list(range(3, 6))
    for j, i in enumerate(ids0):
        W32[i] = base0 + rng2.standard_normal(H) * 0.05
    for j, i in enumerate(ids1):
        W32[i] = base1 + rng2.standard_normal(H) * 0.05
    Wsets = [ids0, ids1]
    d0 = W32[ids0].mean(axis=0)
    d0 /= np.linalg.norm(d0)
    other = W32[ids1].mean(axis=0)
    other /= np.linalg.norm(other)
    zs = P75.state_z(np.stack([d0, other]), W32, Wsets,
                     np.random.default_rng(5))
    assert np.isfinite(zs).all()
    # raw po check: own direction ranks own tokens near top
    V = W32.shape[0]
    U = np.stack([d0, other]) @ W32.T
    po_own = float(np.mean([(U[0] < U[0][t]).sum() for t in ids0])) / V
    po_cross = float(np.mean([(U[1] < U[1][t]).sum() for t in ids0])) / V
    assert po_own > 0.95 and po_own > po_cross, (po_own, po_cross)
    # template split integrity
    D, keys, ents, cls_of, ent_of = material()
    assert len(keys) == 216 and len(ents) == 36
    for t in TEMPLATES:
        rows = [i for i, k in enumerate(keys)
                if k.split('|')[0][:2] == t]
        assert len(rows) == 72
        assert all(keys[i].split('|')[1] == ent_of[i] for i in rows)
    log('selftest PASS')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        os.makedirs(RES, exist_ok=True)
        selftest()
    else:
        main()
