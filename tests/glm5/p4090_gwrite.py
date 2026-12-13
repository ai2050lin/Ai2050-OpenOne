# P4090 gemma 写入机制三问 —— P4066/P4084 对位（漂移轴 u31）
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4065_driftsem as P65         # noqa: E402  (load_inputs/compute_axes)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4090_gwrite')
SEED = 4090
N_LAYERS = 34
BATCH = 24
N_RANDDIR = 20
HH_LAYERS = [25, 28, 31, 33]
GATE_FRAC = 0.6
GATE_Z = 2.0


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def band_from_profile(comp):
    """P84 band rule: consecutive |inc| >= 1% of total, widest window."""
    inc = np.abs(np.diff(comp))
    total = float(np.abs(comp).sum())
    if total < 1e-9:
        return dict(band=(0, 0), frac=0.0, main_layer=0)
    thr = 0.01 * total
    best = (0, 0)
    s = None
    for i, v in enumerate(inc):
        if v >= thr:
            if s is None:
                s = i
        else:
            if s is not None:
                if i - s > best[1] - best[0]:
                    best = (s, i)
                s = None
    if s is not None and (len(inc) - s) - 0 > best[1] - best[0]:
        best = (s, len(inc))
    b0, b1 = best
    inb = float(np.abs(comp[b0:b1 + 1]).sum()) if b1 > b0 else 0.0
    main = int(b0 + int(np.argmax(np.abs(comp[b0:b1 + 1])))) if b1 > b0 \
        else 0
    return dict(band=(int(b0), int(b1 + 1)), frac=inb / total,
                main_layer=main)


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: axis deterministic recomputation (P4065 recipe)
    D2 = P65.load_inputs()
    axes2, _ = P65.compute_axes(D2)
    u31 = np.asarray(P65.compute_axes(P65.load_inputs())[0][31],
                     dtype=np.float64)
    u31b = np.asarray(axes2[31], dtype=np.float64)
    cos = float(abs(u31 @ u31b))
    log(f'trap-A u31 recompute cos={cos:.9f}')
    assert cos > 0.9999, f'trap-A {cos}'
    # 口径注记：u31 = 类内中心化 + per-class ISA-BASE + axis_from_ops(M)，
    # 与简单 ISA-BASE 均值差 cos=0.53（非同一方向，如实登记）
    # trap-B: neuron_conc aligned
    import p4084_qwrite as P84
    inter = 500
    g = np.ones(inter)
    g[:50] = 10.0
    dhb = np.stack([g * 3.0, -g * 3.0, rng.standard_normal(inter) * 0.01])
    Wd_r = rng.standard_normal((20, inter))
    Wd_r /= np.linalg.norm(Wd_r, axis=1, keepdims=True)
    res = P84.neuron_conc(g, Wd_r, dhb, topn=50)
    assert res['z'] > 5, f"trap-B {res['z']}"
    log('trap-B PASS')
    # trap-C: normalization
    hh = rng.standard_normal((5, 2560)) + 5.0
    hn = hh / np.linalg.norm(hh, axis=1, keepdims=True)
    assert np.allclose(np.linalg.norm(hn, axis=1), 1.0, atol=1e-9)
    log('trap-C PASS')
    log('selftest ALL PASS')


def run_main():
    log('main begin (gemma-3-4b-it, 216 sentences)')
    D = P65.load_inputs()
    axes, _ = P65.compute_axes(D)
    u31 = np.asarray(axes[31], dtype=np.float64)
    keys = D['keys']
    ents = D['ents']
    classes = D['classes']
    ce = D['ce']
    e2c = D['e2c']
    sents = [D['m']['sentences'][k] for k in keys]
    pos_of = {k: i for i, k in enumerate(keys)}
    templates = sorted({k.split('|')[0][:-3] for k in keys})
    log(f'templates={templates} n={len(keys)}')

    import torch
    from kv_bf_gemma3 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    t = torch
    rng = np.random.default_rng(SEED)
    ut = t.from_numpy(np.ascontiguousarray(u31.astype(np.float32))).cuda()
    vd = rng.standard_normal((N_RANDDIR, u31.shape[0]))
    vd = vd / np.linalg.norm(vd, axis=1, keepdims=True)
    vt = [t.from_numpy(np.ascontiguousarray(
        vd[r].astype(np.float32))).cuda() for r in range(N_RANDDIR)]
    n = len(sents)
    inter = model.inter
    ao_u = np.zeros((N_LAYERS, n))
    mo_u = np.zeros((N_LAYERS, n))
    onorm = np.zeros((N_LAYERS, n))
    hh_cap = {L: np.zeros((n, inter), dtype=np.float16) for L in HH_LAYERS}
    wd = {}
    pad = model.tok.pad_token_id
    done = 0
    t0 = time.time()
    with t.no_grad():
        for st_ in range(0, n, BATCH):
            chunk = sents[st_:st_ + BATCH]
            nn = len(chunk)
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            assert bool(vb[:, width - 1].all()) and bool(
                vb[:, width - 2].all()), 'tail cols'
            r1 = width - 2
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.post_attention_layernorm(
                        layer.self_attn.o_proj(z))
                    h = layer.pre_feedforward_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    mo = layer.mlp.down_proj(hh)
                    out = pp + layer.post_feedforward_layernorm(mo)
                    xb = out
                    ao_w = layer.post_attention_layernorm(
                        layer.self_attn.o_proj(z))
                    mo_w = layer.post_feedforward_layernorm(mo)
                    ao_v = ao_w[range(nn), r1].float()
                    mo_v = mo_w[range(nn), r1].float()
                    ov = out[range(nn), r1].float()
                    ao_u[b, st_:st_ + nn] = (ao_v @ ut).cpu().numpy()
                    mo_u[b, st_:st_ + nn] = (mo_v @ ut).cpu().numpy()
                    onorm[b, st_:st_ + nn] = ov.norm(dim=1).cpu().numpy()
                    if b in HH_LAYERS:
                        hh_cap[b][st_:st_ + nn] = hh[range(nn), r1].float(
                            ).cpu().numpy().astype(np.float16)
                        w = layer.mlp.down_proj.weight.to(t.float32)
                        wd[b] = {'u': (w.t() @ ut).cpu().numpy(),
                                 'rand': np.stack(
                                     [(w.t() @ vt[r]).cpu().numpy()
                                      for r in range(N_RANDDIR)])}
            done += nn
            log(f'packet {st_ // BATCH + 1}/{(n + BATCH - 1) // BATCH} '
                f'done={done}/{n} elapsed={time.time() - t0:.0f}s')
    model.close()

    # class-level ISA-BASE contrast profiles (keys are 3-segment:
    # '{t}ISA|{e}|{g}' / '{t}BASE|{e}|{c}')
    def isa_base_lists(c):
        isa, base = [], []
        for e in ce[c]:
            for tp in templates:
                k1 = f'{tp}ISA|{e}|{D["e2g"][e]}'
                k2 = f'{tp}BASE|{e}|{e2c[e]}'
                if k1 in pos_of:
                    isa.append(pos_of[k1])
                if k2 in pos_of:
                    base.append(pos_of[k2])
        return isa, base

    def cls_contr(V):
        Dp = np.zeros(N_LAYERS)
        for c in classes:
            isa, base = isa_base_lists(c)
            if isa and base:
                Dp += V[:, isa].mean(axis=1) - V[:, base].mean(axis=1)
        return Dp / len(classes)

    comp_raw = cls_contr(ao_u + mo_u)   # total write contrast
    comp_norm = cls_contr((ao_u + mo_u) / np.maximum(onorm, 1e-12))
    band_raw = band_from_profile(comp_raw)
    band_norm = band_from_profile(comp_norm)
    log(f"A1raw comp[0]={comp_raw[0]:.4f} comp[-1]={comp_raw[-1]:.4f} "
        f"band={band_raw['band']} frac={band_raw['frac']:.3f} "
        f"mainL={band_raw['main_layer']}")
    log(f"A1norm band={band_norm['band']} frac={band_norm['frac']:.3f} "
        f"mainL={band_norm['main_layer']}")
    # A2 module domination (sum |D| over deep half)
    Da = cls_contr(ao_u)
    Dm = cls_contr(mo_u)
    cum_a = float(np.abs(Da[N_LAYERS // 2:]).sum())
    cum_m = float(np.abs(Dm[N_LAYERS // 2:]).sum())
    ratio = cum_m / max(cum_a, 1e-12)
    main_mod = 'MLP' if cum_m > cum_a else 'ATTN'
    log(f'A2: main={main_mod} ratio={ratio:.2f} '
        f'cum_attn={cum_a:.4f} cum_mlp={cum_m:.4f}')
    Dan = cls_contr(ao_u / np.maximum(onorm, 1e-12))
    Dmn = cls_contr(mo_u / np.maximum(onorm, 1e-12))
    cum_an = float(np.abs(Dan[N_LAYERS // 2:]).sum())
    cum_mn = float(np.abs(Dmn[N_LAYERS // 2:]).sum())
    log(f'A2norm: main={"MLP" if cum_mn > cum_an else "ATTN"} '
        f'ratio={cum_mn / max(cum_an, 1e-12):.2f}')
    # A3 neuron concentration per captured layer
    import p4084_qwrite as P84
    a3 = {}
    for L in HH_LAYERS:
        hh = hh_cap[L]
        dhb = np.zeros((len(classes), inter))
        for ci, c in enumerate(classes):
            isa, base = isa_base_lists(c)
            assert isa and base, f'empty class contrast {c}'
            dhb[ci] = hh[isa].mean(axis=0) - hh[base].mean(axis=0)
        r = P84.neuron_conc(wd[L]['u'], wd[L]['rand'], dhb)
        hn = (hh / np.linalg.norm(hh.astype(np.float64), axis=1,
                                  keepdims=True)).astype(np.float16)
        dhbn = np.zeros((len(classes), inter))
        for ci, c in enumerate(classes):
            isa, base = isa_base_lists(c)
            dhbn[ci] = hn[isa].mean(axis=0) - hn[base].mean(axis=0)
        rn = P84.neuron_conc(wd[L]['u'], wd[L]['rand'], dhbn)
        a3[L] = {'raw_z': r['z'], 'raw_s': r['s_axis'],
                 'norm_z': rn['z'], 'norm_s': rn['s_axis']}
        log(f'A3 L{L}: raw z={r["z"]:.2f} norm z={rn["z"]:.2f}')
    z_max = max(max(a3[L]['raw_z'], a3[L]['norm_z']) for L in HH_LAYERS)
    g_w1 = band_raw['frac'] < GATE_FRAC
    g_w3 = z_max >= GATE_Z
    verdict = ('WRITE_SCATTERED' if g_w1 else 'WRITE_BAND') + \
              ('_MLP' if main_mod == 'MLP' else '_ATTN') + \
              ('_NEURON' if g_w3 else '_NONNEURON')
    report = {'meta': {'phase': 4090, 'model': 'gemma-3-4b-it',
                       'n': n, 'axis': 'u31 drift (P4065)'},
              'a1_raw': {'comp': comp_raw.tolist(), 'band': band_raw},
              'a1_norm': {'comp': comp_norm.tolist(), 'band': band_norm},
              'a2': {'main_mod': main_mod, 'ratio': ratio,
                     'cum_attn': cum_a, 'cum_mlp': cum_m,
                     'norm_ratio': cum_mn / max(cum_an, 1e-12)},
              'a3': a3,
              'gates': {'G_W1_scattered': g_w1, 'G_W3_neuron': g_w3},
              'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT: {verdict}')


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
