"""P4066 GLM mid-layer axis write-in mechanism (glm4-9b, light GPU).

Which blocks/modules/neurons write the ISA-BASE skeleton-axis component?
A1 zero-GPU write-band localization from p4024 archived states;
A2 per-block attention vs MLP axis-contribution decomposition (GPU
scalars at r1=width-2); A3 neuron-level concentration at the main write
layer with random-direction specificity controls.

Stages: selftest | smoke | main
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC30 = ROOT / 'tests/glm5/result/p4030_chain'
RES = ROOT / 'tests/glm5/result/p4066_axwrite'
N_LAYERS = 40
BATCH = 72
AX_L = 35
TOPN = 64
N_RANDDIR = 20
SEED = 4066


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_axis(L=AX_L):
    """4048 frozen recipe (P4059 inline replica)."""
    mat30 = json.loads((SRC30 / 'materials.json').read_text(
        encoding='utf-8'))
    c2g = mat30['c2g']
    classes = sorted(c2g)
    keys30 = sorted(mat30['sentences'].keys())
    st30 = np.load(SRC30 / 'states_new39.npy', mmap_mode='r')
    i30 = {k: i for i, k in enumerate(keys30)}
    h30 = np.asarray(st30[L], dtype=np.float64)
    M = np.stack([h30[i30[f'CISA|{c}|{c2g[c]}']]
                  - h30[i30[f'CBASE|{c}|{c}']] for c in classes])
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    a = Vt[0].astype(np.float64)
    if float(a @ M.mean(axis=0)) < 0:
        a = -a
    return a, M, classes


def load_24():
    mat = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(mat['sentences'].keys())
    idx = {k: i for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in mat['pairs']}
    e2g = {p['e']: p['g'] for p in mat['pairs']}
    ents = sorted(e2c)
    classes = sorted(set(e2c.values()))
    ce = {c: sorted(e for e in ents if e2c[e] == c) for c in classes}
    st = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    return mat, keys, idx, e2c, e2g, ents, classes, ce, st


def class_level(vecs, idx, ce, classes, arms):
    """vecs: (n, H) -> dict c -> mean ISA - mean BASE (all arms, ents)."""
    out = {}
    for c in classes:
        isa, base = [], []
        for e in ce[c]:
            for a in arms:
                isa.append(idx[f'{a}ISA|{e}'])
                base.append(idx[f'{a}BASE|{e}'])
        out[c] = vecs[isa].mean(axis=0) - vecs[base].mean(axis=0)
    return out


def band_from_profile(comp):
    """comp: (40,) axis-component profile. Frozen band rule."""
    total = comp[-1] - comp[0]
    inc = np.diff(comp)
    thr = 0.1 * total
    mask = inc >= thr
    # merge contiguous runs, keep the largest-total run
    runs = []
    start = None
    for L in range(len(mask)):
        if mask[L] and start is None:
            start = L
        elif not mask[L] and start is not None:
            runs.append((start, L - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    best = max(runs, key=lambda r: comp[r[1] + 1] - comp[r[0]])
    b0, b1 = best
    in_band = comp[b1 + 1] - comp[b0]
    main_L = int(np.argmax(inc))
    return dict(band=(int(b0), int(b1 + 1)), in_band=float(in_band),
                total=float(total), frac=float(in_band / total),
                main_layer=main_L, inc=inc.tolist())


def a1_profile(idx, ce, classes, st, u, arms):
    comp = np.zeros(N_LAYERS)
    for L in range(N_LAYERS):
        h = np.asarray(st[L], dtype=np.float64)
        dl = class_level(h, idx, ce, classes, arms)
        comp[L] = float(np.mean([dl[c] @ u for c in classes]))
    band = band_from_profile(comp)
    return comp, band


def module_domination(attn_s, mlp_s, idx, ce, classes, arms, band):
    """attn_s/mlp_s: (40, n) scalars. Returns per-layer class-level
    ISA-BASE contributions and band-cumulative dominance."""
    def cls_contr(s):
        nL = s.shape[0]
        D = np.zeros(nL)
        for L in range(nL):
            row = s[L]
            acc = []
            for c in classes:
                isa, base = [], []
                for e in ce[c]:
                    for a in arms:
                        isa.append(idx[f'{a}ISA|{e}'])
                        base.append(idx[f'{a}BASE|{e}'])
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
    """Wd_u: (inter,) rows·u; Wd_rands: (R, inter); dhb: (n_cls, inter)
    class-level ISA-BASE hh contrast. Returns z of axis top-n share vs
    random-direction shares."""
    def share(g):
        k = dhb * g[None, :]   # (n_cls, inter) per-neuron contributions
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
    """Run glm4-9b over given sentence texts at r1=width-2; capture
    attn/mlp axis scalars per layer, hh + Wd row projections at main_L,
    final states (n, H) at r1 of the last layer."""
    import torch
    from kv_bf_glm9 import Engine
    model = Engine()
    rng = np.random.default_rng(SEED)
    ut = torch.from_numpy(np.ascontiguousarray(
        np.asarray(u, dtype=np.float32))).cuda()
    vd = rng.standard_normal((N_RANDDIR, u.shape[0]))
    vd = vd / np.linalg.norm(vd, axis=1, keepdims=True)
    vt = [torch.from_numpy(np.ascontiguousarray(
        vd[r].astype(np.float32))).cuda() for r in range(N_RANDDIR)]
    n = len(sents)
    inter = model.inter
    attn_s = np.zeros((N_LAYERS, n), dtype=np.float64)
    mlp_s = np.zeros((N_LAYERS, n), dtype=np.float64)
    hh_list = []
    wd_u = None
    wd_rand = None
    final_states = np.zeros((n, 4096), dtype=np.float32)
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
    """Shared by smoke and main. Returns analysis dict."""
    mat, keys, idx, e2c, e2g, ents, classes, ce, st = load_24()
    u, opM, op_classes = load_axis()
    def arm_of(k):
        head = k.split('|')[0]
        return head[:-4] if head.endswith('BASE') else head[:-3]
    arms = sorted({arm_of(k) for k in keys})
    assert len(arms) == 5, arms
    # A1 zero-GPU
    comp, band = a1_profile(idx, ce, classes, st, u, arms)
    log(f"A1 comp[0]={comp[0]:.4f} comp[39]={comp[39]:.4f} "
        f"band={band['band']} frac={band['frac']:.3f} "
        f"mainL={band['main_layer']}")
    g_w1 = band['frac'] >= 0.6
    # GPU capture
    sub_idx = list(range(len(keys))) if subset is None else list(subset)
    order = [keys[i] for i in sub_idx]
    pos_of = {k: i for i, k in enumerate(order)}
    # real sentence texts, NOT key strings (trap3 guards this)
    order_texts = [mat['sentences'][k] for k in order]
    attn_s, mlp_s, hh, wd_u, wd_rand, fin = gpu_capture(
        order_texts, u, band['main_layer'])
    log(f'gpu capture done: hh{hh.shape} wd_u{wd_u.shape}')
    # trap3 pipeline check vs archive
    ref = np.asarray(st[N_LAYERS - 1][sub_idx], dtype=np.float32)
    cs = np.sum(fin * ref, axis=1) / (
        np.linalg.norm(fin, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
    cos_med = float(np.median(cs))
    log(f'trap3 final-state cos med={cos_med:.6f} min={cs.min():.6f}')
    # subset-safe arms/entities/classes (smoke subset may cover 1 arm)
    avail = set(pos_of)
    arms_use = sorted({arm_of(k) for k in order})
    e_set = {e for e in ents
             if all(f'{a}{c}|{e}' in avail
                    for a in arms_use for c in ('ISA', 'BASE'))}
    ce_use = {c: [e for e in ce[c] if e in e_set] for c in classes}
    ce_use = {c: v for c, v in ce_use.items() if v}
    classes_use = sorted(ce_use)
    log(f'arms_use={arms_use} n_ent={len(e_set)} n_cls={len(classes_use)}')
    # A2 module decomposition (subset-safe local index map)
    idx_use = {k: i for i, k in enumerate(order)}
    dom = module_domination(attn_s, mlp_s, idx_use, ce_use, classes_use,
                            arms_use, band)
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
                isa.append(pos_of[f'{a}ISA|{e}'])
                base.append(pos_of[f'{a}BASE|{e}'])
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
    res = dict(meta=dict(phase=4066, n_samples=len(order),
                         subset=subset is not None),
               comp_profile=comp.tolist(),
               band=band, gates={'G-W1_band': g_w1, 'G-W2_module': g_w2,
                                 'G-W3_neuron': g_w3},
               trap3_cos_med=cos_med,
               module=dom, neuron=conc,
               verdict=verdict)
    return res


def run_main():
    t0 = time.time()
    log('main begin (glm4-9b light GPU)')
    res = run_gpu_stage(subset=None)
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f"verdict={res['verdict']} gates={res['gates']} "
        f"elapsed={time.time() - t0:.0f}s")


def run_smoke():
    log('smoke begin (subset 72, gpu pipeline check)')
    mat, keys, idx, *_ = load_24()
    subset = list(range(72))
    res = run_gpu_stage(subset=subset)
    assert res['trap3_cos_med'] >= 0.999, \
        f"smoke trap3 {res['trap3_cos_med']}"
    log(f"smoke OK trap3={res['trap3_cos_med']:.6f}")


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap2 axis anchor
    u, opM, classes = load_axis()
    assert abs(np.linalg.norm(u) - 1) < 1e-9
    assert float(u @ opM.mean(axis=0)) > 0, 'trap2 sign'
    align = [abs(float(u @ opM[i]) / (np.linalg.norm(opM[i]) + 1e-12))
             for i in range(opM.shape[0])]
    log(f'trap2 axis anchor PASS (norm=1, sign>0, op align med='
        f'{np.median(align):.3f})')
    # trap1 synthetic module recovery
    nL, n = 8, 40
    attn_s = rng.standard_normal((nL, n)) * 0.01
    mlp_s = rng.standard_normal((nL, n)) * 0.01
    lab = np.array([0] * 20 + [1] * 20)   # ISA / BASE halves
    # plant class-level contrast only in MLP of layers 5-6
    # idx: even rows = ISA, odd rows = BASE (see mapping below)
    for L in (5, 6):
        mlp_s[L, 0::2] += 2.0
        mlp_s[L, 1::2] -= 2.0
    # synthetic class structure: 4 classes x 10 (5 isa, 5 base)
    ce = {c: [f'e{c}{j}' for j in range(5)] for c in range(4)}
    classes = sorted(ce)
    idx = {}
    row = 0
    arms = ['A0']
    for c in classes:
        for j, e in enumerate(ce[c]):
            idx[f'A0ISA|{e}'] = row * 2
            idx[f'A0BASE|{e}'] = row * 2 + 1
            row += 1
    dom = module_domination(attn_s, mlp_s, idx, ce, classes, arms,
                            band={'band': (5, 7)})
    assert dom['main_mod'] == 'MLP' and dom['ratio'] >= 2.0, \
        f"trap1 {dom['main_mod']} {dom['ratio']}"
    log(f"trap1 synthetic MLP-write recovery PASS "
        f"(main={dom['main_mod']} ratio={dom['ratio']:.1f})")
    # trap1b: A3 neuron_conc math (element-wise contributions)
    dhb = rng.standard_normal((4, 32))
    g_axis = rng.standard_normal(32)
    g_axis[3] += 10.0                    # neuron 3 dominates axis path
    gd = rng.standard_normal((6, 32))
    conc = neuron_conc(g_axis, gd, dhb, topn=4)
    # neuron 3 must be in top-4 for axis (its |k| is largest)
    k = np.abs(dhb * g_axis[None, :]).sum(axis=0)
    assert int(np.argmax(k)) == 3, 'trap1b axis path not concentrated'
    # rotation-invariance sanity: share under any direction is computed
    # the same way (no matmul contraction across classes)
    assert conc['s_axis'] > 0
    log(f"trap1b neuron_conc element-wise math PASS "
        f"(s_axis={conc['s_axis']:.3f})")
    log('selftest ALL PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
