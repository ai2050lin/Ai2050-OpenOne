# -*- coding: utf-8 -*-
"""P4084 qwen enable-band write mechanism (P4066 counterpart).

Three questions on qwen3-14b with the P4059 frozen ISA axis:
A1 write-band profile (frozen band rule), A2 module domination,
A3 neuron concentration at the main write layer.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
SRC23 = ROOT / 'tests/glm5/result/p4023_xmodel_frame'
RES = ROOT / 'tests/glm5/result/p4084_qwrite'
SEED = 4084
N_LAYERS = 40
AX_L = 35
BATCH = 36
TOPN = 64
N_RANDDIR = 20


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_material():
    m = json.loads((SRC20 / 'materials.json').read_text(encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    idx = {k: i for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in m['pairs']}
    c2g = {p['e']: p['g'] for p in m['pairs']}
    classes = sorted(set(e2c.values()))
    ce = {c: sorted(e for e in e2c if e2c[e] == c) for c in classes}
    st = np.load(SRC23 / 'states_qwen14.npy', mmap_mode='r')
    return m, keys, idx, e2c, c2g, classes, ce, st


def arm_of(key):
    head = key.split('|')[0]
    assert head.endswith(('ISA', 'BASE')), f'bad key {key}'
    return head[:-4] if head.endswith('BASE') else head[:-3]


def load_axis():
    """P4059 frozen recipe inline replica (SRC23 L35 class-level
    ISA-BASE op SVD Vt[0]) + sign normalization (P4066 style)."""
    m, keys, idx, e2c, c2g, classes, ce, st = load_material()
    h = np.asarray(st[AX_L], dtype=np.float64)
    hr = h - h.mean(axis=0)
    rows = []
    for c in classes:
        isa, base = [], []
        for e in ce[c]:
            for t in ('T1', 'T2', 'T3'):
                isa.append(idx[f'{t}ISA|{e}|{c2g[e]}'])
                base.append(idx[f'{t}BASE|{e}|{e2c[e]}'])
        rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
    M = np.stack(rows)
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    u = Vt[0].astype(np.float64)
    if float(u @ M.mean(axis=0)) < 0:
        u = -u
    return u, M, classes


def class_level(vecs, pos_of, ce, classes, arms, keyfmt):
    """vecs: (n, H) -> dict c -> mean ISA - mean BASE."""
    out = {}
    for c in classes:
        isa, base = [], []
        for e in ce[c]:
            for a in arms:
                isa.append(pos_of[keyfmt(a, 'ISA', e, c)])
                base.append(pos_of[keyfmt(a, 'BASE', e, c)])
        out[c] = vecs[isa].mean(axis=0) - vecs[base].mean(axis=0)
    return out


def band_from_profile(comp):
    """Frozen band rule (P4066): runs of single-step increments >= 10%
    of total; keep the largest-total run."""
    total = comp[-1] - comp[0]
    inc = np.diff(comp)
    thr = 0.1 * total
    mask = inc >= thr
    runs, start = [], None
    for L in range(len(mask)):
        if mask[L] and start is None:
            start = L
        elif not mask[L] and start is not None:
            runs.append((start, L - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    if not runs:
        return dict(band=(0, 0), in_band=0.0, total=float(total),
                    frac=0.0, main_layer=int(np.argmax(inc)),
                    inc=inc.tolist())
    best = max(runs, key=lambda r: comp[r[1] + 1] - comp[r[0]])
    b0, b1 = best
    in_band = comp[b1 + 1] - comp[b0]
    return dict(band=(int(b0), int(b1 + 1)), in_band=float(in_band),
                total=float(total), frac=float(in_band / total),
                main_layer=int(np.argmax(inc)), inc=inc.tolist())


def a1_profile(pos_of, ce, classes, arms, keyfmt, st, u):
    """Frozen band rule on the raw profile (GLM P4066 comparable).
    comp_norm (unit-norm states) reported as auxiliary channel:
    separates directional write-in from norm-growth contribution
    (qwen norm channel is strong, P4078)."""
    comp = np.zeros(N_LAYERS)
    comp_norm = np.zeros(N_LAYERS)
    for L in range(N_LAYERS):
        h = np.asarray(st[L], dtype=np.float64)
        dl = class_level(h, pos_of, ce, classes, arms, keyfmt)
        comp[L] = float(np.mean([dl[c] @ u for c in classes]))
        hn = h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-12)
        dln = class_level(hn, pos_of, ce, classes, arms, keyfmt)
        comp_norm[L] = float(np.mean([dln[c] @ u for c in classes]))
    return comp, band_from_profile(comp), comp_norm


def module_domination(attn_s, mlp_s, pos_of, ce, classes, arms, keyfmt,
                      band):
    def cls_contr(s):
        D = np.zeros(s.shape[0])
        for L in range(s.shape[0]):
            row = s[L]
            acc = []
            for c in classes:
                isa, base = [], []
                for e in ce[c]:
                    for a in arms:
                        isa.append(pos_of[keyfmt(a, 'ISA', e, c)])
                        base.append(pos_of[keyfmt(a, 'BASE', e, c)])
                acc.append(row[isa].mean() - row[base].mean())
            D[L] = float(np.mean(acc))
        return D
    D_attn = cls_contr(attn_s)
    D_mlp = cls_contr(mlp_s)
    b0, b1 = band['band']
    cum_a = float(D_attn[b0:b1 + 1].sum())
    cum_m = float(D_mlp[b0:b1 + 1].sum())
    main_mod = 'MLP' if abs(cum_m) >= abs(cum_a) else 'ATTN'
    ratio = (abs(cum_m) / (abs(cum_a) + 1e-12) if main_mod == 'MLP'
             else abs(cum_a) / (abs(cum_m) + 1e-12))
    return dict(D_attn=D_attn.tolist(), D_mlp=D_mlp.tolist(),
                cum_attn=cum_a, cum_mlp=cum_m, main_mod=main_mod,
                ratio=float(ratio))


def neuron_conc(Wd_u, Wd_rands, dhb, topn=TOPN):
    def share(g):
        k = dhb * g[None, :]
        kk = np.abs(k).sum(axis=0)
        tot = kk.sum() + 1e-12
        idx = np.argsort(-kk)[:topn]
        return float(kk[idx].sum() / tot)
    s_u = share(Wd_u)
    s_r = np.array([share(Wd_rands[r]) for r in range(Wd_rands.shape[0])])
    z = (s_u - s_r.mean()) / (s_r.std() + 1e-12)
    return dict(s_axis=s_u, s_rand_mean=float(s_r.mean()),
                s_rand_sd=float(s_r.std()), z=float(z))


def gpu_capture(sents, u, main_L):
    import torch
    import sys
    sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]
    from kv_bf_qwen14 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    rng = np.random.default_rng(SEED)
    ut = torch.from_numpy(np.ascontiguousarray(
        np.asarray(u, dtype=np.float32))).cuda()
    vd = rng.standard_normal((N_RANDDIR, u.shape[0]))
    vd = vd / np.linalg.norm(vd, axis=1, keepdims=True)
    vt = [torch.from_numpy(np.ascontiguousarray(
        vd[r].astype(np.float32))).cuda() for r in range(N_RANDDIR)]
    n = len(sents)
    attn_s = np.zeros((N_LAYERS, n), dtype=np.float64)
    mlp_s = np.zeros((N_LAYERS, n), dtype=np.float64)
    hh_list = []
    wd_u = None
    wd_rand = None
    final_states = np.zeros((n, u.shape[0]), dtype=np.float32)
    pad = model.tok.pad_token_id
    done = 0
    t0 = time.time()
    with model.t.no_grad():
        for st_ in range(0, n, BATCH):
            chunk = sents[st_:st_ + BATCH]
            nn = len(chunk)
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            assert bool(vb[:, width - 1].all()) and bool(
                vb[:, width - 2].all()), 'tail cols not all content'
            r1 = width - 2
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            out = None
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    ao = layer.self_attn.o_proj(z)
                    pp = xb + ao
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    mo = layer.mlp.down_proj(hh)
                    out = pp + mo
                    xb = out
                    attn_s[b, st_:st_ + nn] = \
                        (ao[range(nn), r1].float() @ ut).cpu().numpy()
                    mlp_s[b, st_:st_ + nn] = \
                        (mo[range(nn), r1].float() @ ut).cpu().numpy()
                    if b == main_L:
                        hh_list.append(
                            hh[range(nn), r1].float().cpu()
                            .numpy().astype(np.float16))
                        w = layer.mlp.down_proj.weight
                        wf = w.to(torch.float32)
                        wd_u = (wf.T @ ut).cpu().numpy()
                        wd_rand = np.stack(
                            [(wf.T @ vt[r]).cpu().numpy()
                             for r in range(N_RANDDIR)])
            final_states[st_:st_ + nn] = \
                out[range(nn), r1].float().cpu().numpy()
            done += nn
            log(f'gpu packet {st_ // BATCH + 1}/{(n + BATCH - 1) // BATCH}'
                f' done={done}/{n} elapsed={time.time() - t0:.0f}s')
    hh_all = np.concatenate(hh_list, axis=0)
    model.close()
    return attn_s, mlp_s, hh_all, wd_u, wd_rand, final_states


def run_gpu_stage(subset=None):
    m, keys, idx, e2c, c2g, classes, ce, st = load_material()

    def keyfmt(a, cond, e, c):
        if cond == 'ISA':
            return f'{a}ISA|{e}|{c2g[e]}'
        return f'{a}BASE|{e}|{e2c[e]}'

    arms = sorted({arm_of(k) for k in keys})
    assert arms == ['T1', 'T2', 'T3'], arms
    sub_idx = list(range(len(keys))) if subset is None else list(subset)
    order = [keys[i] for i in sub_idx]
    pos_of = {k: i for i, k in enumerate(order)}
    order_texts = [m['sentences'][k] for k in order]
    # trap3: real sentence texts, not key strings
    for s in order_texts[:5]:
        assert '|' not in s and any(ord(ch) > 127 for ch in s), \
            f'suspicious non-text: {s[:30]}'
    u, M, _ = load_axis()
    assert abs(np.linalg.norm(u) - 1) < 1e-9, 'u not unit'
    assert float(u @ M.mean(axis=0)) > 0, 'sign norm failed'
    # trap-A: axis reconstruction
    _, _, Vt2 = np.linalg.svd(M, full_matrices=False)
    v0 = Vt2[0]
    if float(v0 @ M.mean(axis=0)) < 0:
        v0 = -v0
    assert abs(float(u @ v0) - 1) < 1e-9, 'trap-A axis reconstruction'
    log('trap-A axis reconstruction PASS')

    comp, band, comp_norm = a1_profile(idx, ce, classes, arms, keyfmt,
                                       st, u)
    log(f"A1 comp[0]={comp[0]:.4f} comp[39]={comp[39]:.4f} "
        f"band={band['band']} frac={band['frac']:.3f} "
        f"mainL={band['main_layer']}")
    log(f"A1norm comp_norm[0]={comp_norm[0]:.4f} "
        f"comp_norm[39]={comp_norm[39]:.4f} "
        f"normband={band_from_profile(comp_norm)['band']}")
    g_w1 = band['frac'] >= 0.6
    # enable-band overlap check (P4068 band {30,31,32})
    eb = set(range(30, 33))
    wb = set(range(band['band'][0], band['band'][1]))
    overlap = sorted(eb & wb)
    log(f'enable-band overlap: {overlap}')

    attn_s, mlp_s, hh, wd_u, wd_rand, fin = gpu_capture(
        order_texts, u, band['main_layer'])
    log(f'gpu capture done: hh{hh.shape} wd_u{wd_u.shape}')
    # trap3 pipeline check vs archive
    ref = np.asarray(st[N_LAYERS - 1][sub_idx], dtype=np.float32)
    cs = np.sum(fin * ref, axis=1) / (
        np.linalg.norm(fin, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
    cos_med = float(np.median(cs))
    log(f'trap3 final-state cos med={cos_med:.6f} min={cs.min():.6f}')

    # subset-safe entities/classes (all arms x ISA/BASE present)
    arms_use = sorted({arm_of(k) for k in order})
    e_set = {e for e in e2c
             if all(keyfmt(a, cond, e, e2c[e] if cond == 'BASE'
                           else c2g[e]) in pos_of
                    for a in arms_use for cond in ('ISA', 'BASE'))}
    ce_use = {c: [e for e in ce[c] if e in e_set] for c in classes}
    ce_use = {c: v for c, v in ce_use.items() if v}
    classes_use = sorted(ce_use)
    log(f'arms_use={arms_use} n_ent={len(e_set)} '
        f'n_cls={len(classes_use)}')
    dom = module_domination(attn_s, mlp_s, pos_of, ce_use, classes_use,
                            arms_use, keyfmt, band)
    log(f"A2 main_mod={dom['main_mod']} ratio={dom['ratio']:.2f} "
        f"cum_attn={dom['cum_attn']:.4f} cum_mlp={dom['cum_mlp']:.4f}")
    g_w2 = dom['ratio'] >= 2.0
    # A3 neuron concentration (class-level hh contrast)
    isa_m = np.zeros((len(classes_use), hh.shape[1]))
    base_m = np.zeros((len(classes_use), hh.shape[1]))
    for ci, c in enumerate(classes_use):
        isa, base = [], []
        for e in ce_use[c]:
            for a in arms_use:
                isa.append(pos_of[keyfmt(a, 'ISA', e, c)])
                base.append(pos_of[keyfmt(a, 'BASE', e, c)])
        isa_m[ci] = hh[isa].mean(axis=0)
        base_m[ci] = hh[base].mean(axis=0)
    dhb = isa_m - base_m
    conc = neuron_conc(wd_u, wd_rand, dhb)
    log(f"A3 s_axis={conc['s_axis']:.4f} s_rand={conc['s_rand_mean']:.4f}"
        f"+-{conc['s_rand_sd']:.4f} z={conc['z']:.2f}")
    g_w3 = conc['z'] >= 2.0
    verdict = (f"WRITE_{band['band'][0]}-{band['band'][1]}_"
               f"{dom['main_mod'] if g_w2 else 'MIXED'}_"
               f"{'NEURON_CONC' if g_w3 else 'NEURON_NOSPEC'}"
               if g_w1 else 'WRITE_SCATTERED')
    res = dict(meta=dict(phase=4084, n_samples=len(order),
                         subset=subset is not None, ax_l=AX_L,
                         model='qwen3-14b'),
               comp_profile=comp.tolist(),
               comp_norm_profile=comp_norm.tolist(),
               band=band,
               enable_band_overlap=overlap,
               gates={'G-W1_band': g_w1, 'G-W2_module': g_w2,
                      'G-W3_neuron': g_w3},
               trap3_cos_med=cos_med, module=dom, neuron=conc,
               verdict=verdict)
    return res


def run_main():
    t0 = time.time()
    log('main begin (qwen3-14b light GPU)')
    res = run_gpu_stage(subset=None)
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f"verdict={res['verdict']} gates={res['gates']} "
        f"elapsed={time.time() - t0:.0f}s")


def run_smoke():
    log('smoke begin (subset: T1 pairs of 6 entities, gpu pipeline check)')
    m, keys, idx, e2c, c2g, classes, ce, st = load_material()
    ents = sorted(e2c)
    subset = []
    for e in ents[:6]:
        for t in ('T1',):
            subset.append(idx[f'{t}ISA|{e}|{c2g[e]}'])
            subset.append(idx[f'{t}BASE|{e}|{e2c[e]}'])
    res = run_gpu_stage(subset=subset)
    assert res['trap3_cos_med'] >= 0.999, f'smoke trap3 {res["trap3_cos_med"]}'
    log(f"smoke OK trap3={res['trap3_cos_med']:.6f}")


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap1: scalar dot math
    u = rng.standard_normal(8)
    u /= np.linalg.norm(u)
    X = rng.standard_normal((3, 8))
    s = X @ u
    assert np.allclose(s, [float(X[i] @ u) for i in range(3)])
    log('trap1 scalar dot PASS')
    # trap2: class-level aggregation with arm balance
    ce = {'c1': ['a', 'b'], 'c2': ['c']}
    classes = sorted(ce)
    arms = ['T1', 'T2']

    def kf(a, cond, e, c):
        return f'{a}{cond}|{e}|{c}'

    vecs = {}
    for e in ('a', 'b', 'c'):
        for t in arms:
            vecs[f'{t}ISA|{e}|g'] = rng.standard_normal(4) + 10.0
            vecs[f'{t}BASE|{e}|y'] = rng.standard_normal(4)
    pos_of = {k: i for i, k in enumerate(sorted(vecs))}
    V = np.stack([vecs[k] for k in sorted(vecs)])
    dl = class_level(V, pos_of, ce, classes, arms,
                     lambda a, cond, e, c:
                     f'{a}ISA|{e}|g' if cond == 'ISA'
                     else f'{a}BASE|{e}|y')
    kf2 = lambda a, cond, e, c: \
        f'{a}ISA|{e}|g' if cond == 'ISA' else f'{a}BASE|{e}|y'
    for c in classes:
        isa_m = np.mean([vecs[kf2(t, 'ISA', e, c)]
                         for e in ce[c] for t in arms], axis=0)
        base_m = np.mean([vecs[kf2(t, 'BASE', e, c)]
                          for e in ce[c] for t in arms], axis=0)
        assert np.allclose(dl[c], isa_m - base_m), f'trap2 {c}'
    log('trap2 class aggregation PASS')
    # trap-B: band rule on synthetic profiles
    lin = np.linspace(0, 5, 40)
    b = band_from_profile(lin)
    assert b['frac'] == 0.0, f'trap-B linear frac {b["frac"]}'
    jump = np.zeros(40)
    jump[20:] = 5.0
    b2 = band_from_profile(jump)
    assert b2['band'][0] == 19 and b2['band'][1] == 20, \
        f'trap-B jump band {b2["band"]}'
    log('trap-B band rule PASS')
    log('selftest ALL PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    {'selftest': run_selftest, 'smoke': run_smoke,
     'main': run_main}[a.stage]()
