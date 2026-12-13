# P4089 qwen 神经元特异归一化口径复测 —— 范数通道污染检验
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4084_qwrite as P84          # noqa: E402  (load_material/load_axis/
                                    #  neuron_conc/class_level/常量)
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4089_qnormre')
SEED = 4084                          # 与 P84 相同 seed（wd_rand 一致）
N_LAYERS = 40
GATE_Z = 2.0
RAW_Z_ANCHOR = 15.391578139832154
RAW_TOL = 0.5


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-B: neuron_conc synthetic — dense axis profile with peak
    inter = 500
    g = np.ones(inter)
    g[:50] = 10.0                                   # axis peak neurons
    dhb = np.stack([g * 3.0, -g * 3.0,
                    rng.standard_normal(inter) * 0.01])
    Wd_u = g.copy()                                 # dense with peak
    Wd_r = rng.standard_normal((20, inter))
    Wd_r /= np.linalg.norm(Wd_r, axis=1, keepdims=True)
    res = P84.neuron_conc(Wd_u, Wd_r, dhb, topn=50)
    assert res['z'] > 5, f"trap-B aligned z {res['z']}"
    # 中性合成例不可构造：null 由真实数据随机方向分布承载（Wd_u 峰结构
    # 使任何合成 dhb 的轴 top50 份额高于随机方向），如实登记。
    log('trap-B neuron_conc aligned PASS (neutral synthetic infeasible)')
    # trap-C: normalization
    hh = rng.standard_normal((5, 4096)) + 5.0
    hn = hh / np.linalg.norm(hh, axis=1, keepdims=True)
    assert np.allclose(np.linalg.norm(hn, axis=1), 1.0, atol=1e-9)
    log('trap-C normalization PASS')
    # trap-A: axis
    u, M, _ = P84.load_axis()
    assert abs(np.linalg.norm(u) - 1) < 1e-9
    assert float(u @ M.mean(axis=0)) > 0
    log('trap-A axis PASS')
    log('selftest ALL PASS')


def gpu_capture_all(sents, u):
    """One forward. Returns per-layer ao@u, mo@u, ||out|| (n,40) and
    hh@34, hh@38 (n,inter) fp16, wd dict for both layers."""
    import torch
    from kv_bf_qwen14 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    t = torch
    rng = np.random.default_rng(SEED)
    ut = t.from_numpy(np.ascontiguousarray(
        np.asarray(u, dtype=np.float32))).cuda()
    vd = rng.standard_normal((P84.N_RANDDIR, u.shape[0]))
    vd = vd / np.linalg.norm(vd, axis=1, keepdims=True)
    vt = [t.from_numpy(np.ascontiguousarray(
        vd[r].astype(np.float32))).cuda() for r in range(P84.N_RANDDIR)]
    n = len(sents)
    inter = model.inter
    ao_u = np.zeros((N_LAYERS, n))
    mo_u = np.zeros((N_LAYERS, n))
    onorm = np.zeros((N_LAYERS, n))
    hh34 = np.zeros((n, inter), dtype=np.float16)
    hh38 = np.zeros((n, inter), dtype=np.float16)
    wd = {}
    pad = model.tok.pad_token_id
    done = 0
    t0 = time.time()
    with t.no_grad():
        for st in range(0, n, P84.BATCH):
            chunk = sents[st:st + P84.BATCH]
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
                    ao = layer.self_attn.o_proj(z)
                    pp = xb + ao
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    mo = layer.mlp.down_proj(hh)
                    out = pp + mo
                    xb = out
                    ao_v = ao[range(nn), r1].float()
                    mo_v = mo[range(nn), r1].float()
                    ov = out[range(nn), r1].float()
                    ao_u[b, st:st + nn] = (ao_v @ ut).cpu().numpy()
                    mo_u[b, st:st + nn] = (mo_v @ ut).cpu().numpy()
                    onorm[b, st:st + nn] = ov.norm(dim=1).cpu().numpy()
                    if b == 34:
                        hh34[st:st + nn] = hh[range(nn), r1].float().cpu(
                            ).numpy().astype(np.float16)
                        w = layer.mlp.down_proj.weight.to(t.float32)
                        wd[34] = {'u': (w.t() @ ut).cpu().numpy(),
                                  'rand': np.stack(
                                      [(w.t() @ vt[r]).cpu().numpy()
                                       for r in range(P84.N_RANDDIR)])}
                    if b == 38:
                        hh38[st:st + nn] = hh[range(nn), r1].float().cpu(
                            ).numpy().astype(np.float16)
                        w = layer.mlp.down_proj.weight.to(t.float32)
                        wd[38] = {'u': (w.t() @ ut).cpu().numpy(),
                                  'rand': np.stack(
                                      [(w.t() @ vt[r]).cpu().numpy()
                                       for r in range(P84.N_RANDDIR)])}
            done += nn
            log(f'packet {st // P84.BATCH + 1}/'
                f'{(n + P84.BATCH - 1) // P84.BATCH} done={done}/{n} '
                f'elapsed={time.time() - t0:.0f}s')
    model.close()
    return ao_u, mo_u, onorm, hh34, hh38, wd


def run_main():
    log('main begin (qwen3-14b, 216 sentences, 1 forward)')
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()

    def keyfmt(a, cond, e, c):
        if cond == 'ISA':
            return f'{a}ISA|{e}|{c2g[e]}'
        return f'{a}BASE|{e}|{e2c[e]}'

    arms = sorted({P84.arm_of(k) for k in keys})
    pos_of = {k: i for i, k in enumerate(keys)}
    sents = [m['sentences'][k] for k in keys]
    u, M, _ = P84.load_axis()
    ao_u, mo_u, onorm, hh34, hh38, wd = gpu_capture_all(sents, u)
    # normalized contributions
    aoc = ao_u / np.maximum(onorm, 1e-12)
    moc = mo_u / np.maximum(onorm, 1e-12)
    # A2norm: class-level contrast profiles
    def cls_contr(V):
        D = np.zeros((len(classes), N_LAYERS))
        for ci, c in enumerate(classes):
            isa, base = [], []
            for e in ce[c]:
                for a in arms:
                    isa.append(pos_of[keyfmt(a, 'ISA', e, c)])
                    base.append(pos_of[keyfmt(a, 'BASE', e, c)])
            isa = np.array(isa)
            base = np.array(base)
            D[ci] = V[:, isa].mean(axis=1) - V[:, base].mean(axis=1)
        return D.mean(axis=0)

    Dm_norm = cls_contr(moc)
    Da_norm = cls_contr(aoc)
    cum_a = float(np.abs(Da_norm[20:]).sum())
    cum_m = float(np.abs(Dm_norm[20:]).sum())
    ratio_norm = cum_m / max(cum_a, 1e-12)
    main_mod = 'MLP' if cum_m > cum_a else 'ATTN'
    log(f'A2norm: main={main_mod} ratio={ratio_norm:.2f} '
        f'cum_attn={cum_a:.4f} cum_mlp={cum_m:.4f}')
    # A3 raw@38 anchor + norm variants
    def dhb_from(hh):
        """P84 semantics: per-class mean over fp16 hh rows (no upcast)."""
        dhb = np.zeros((len(classes), hh.shape[1]))
        for ci, c in enumerate(classes):
            isa, base = [], []
            for e in ce[c]:
                for a in arms:
                    isa.append(pos_of[keyfmt(a, 'ISA', e, c)])
                    base.append(pos_of[keyfmt(a, 'BASE', e, c)])
            dhb[ci] = hh[isa].mean(axis=0) - hh[base].mean(axis=0)
        return dhb

    z_raw38 = P84.neuron_conc(wd[38]['u'], wd[38]['rand'], dhb_from(hh38))
    hn38 = (hh38 / np.linalg.norm(hh38.astype(np.float64),
                                   axis=1, keepdims=True)).astype(np.float16)
    hn34 = (hh34 / np.linalg.norm(hh34.astype(np.float64),
                                   axis=1, keepdims=True)).astype(np.float16)
    z_norm38 = P84.neuron_conc(wd[38]['u'], wd[38]['rand'], dhb_from(hn38))
    z_norm34 = P84.neuron_conc(wd[34]['u'], wd[34]['rand'], dhb_from(hn34))
    log(f"A3raw@38: s_axis={z_raw38['s_axis']:.4f} "
        f"z={z_raw38['z']:.2f} (anchor {RAW_Z_ANCHOR:.2f})")
    assert abs(z_raw38['z'] - RAW_Z_ANCHOR) < RAW_TOL, 'raw anchor drift'
    log(f"A3norm@38: s_axis={z_norm38['s_axis']:.4f} "
        f"z={z_norm38['z']:.2f}")
    log(f"A3norm@34: s_axis={z_norm34['s_axis']:.4f} "
        f"z={z_norm34['z']:.2f}")
    z_max = max(z_norm38['z'], z_norm34['z'])
    verdict = 'NORM_ROBUST' if z_max >= GATE_Z else 'NORM_ARTIFACT'
    report = {'meta': {'phase': 4089, 'model': 'qwen3-14b', 'n': len(keys)},
              'raw38': z_raw38, 'norm38': z_norm38, 'norm34': z_norm34,
              'a2norm': {'main_mod': main_mod, 'ratio': ratio_norm,
                         'cum_attn': cum_a, 'cum_mlp': cum_m},
              'D_mlp_norm': Dm_norm.tolist(),
              'D_attn_norm': Da_norm.tolist(),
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
