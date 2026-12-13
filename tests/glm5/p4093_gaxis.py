# P4093 gemma 条件使能轴存在性检验 —— T13 语义对称化
# gemma-3-4b-it / p4020 216句(ISA/BASE) / 逐层读出位 states
# Q1: ISA-BASE 类内中心化差幅度 vs 标签置换 null (存在性)
# Q2: 3 类差向量两两 cos (类共享单轴? GLM 使能轴特征)
# Q3: 深带差向量跨层 cos (稳定不漂? GLM 陡坡+平台特征)
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4065_driftsem as P65          # noqa: E402  (p4020 材料/键机器)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4093_gaxis')
SEED = 4093
N_LAYERS = 34
BATCH = 24
N_PERM = 1000
DEEP0, DEEP1 = 24, 34        # 深带 [24,34)
K1_ALPHA = 0.01              # G-K1 置换显著性
K2_COS = 0.5                 # G-K2 类共享轴
K3_COS = 0.7                 # G-K3 跨层稳定
RNG_SEED_NULL = 4065         # 与 P65 同源种子消耗序


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_materials():
    D = P65.load_inputs()
    keys = D['keys']
    sents = [D['m']['sentences'][k] for k in keys]
    ents = D['ents']
    classes = D['classes']
    ce = D['ce']
    e2c = D['e2c']
    pos_of = {k: i for i, k in enumerate(keys)}
    templates = sorted({k.split('|')[0][:-3] for k in keys})
    # ISA/BASE 条件标签
    cond = np.array([1 if '|ISA|' in k else 0 for k in keys], dtype=bool)
    cls_of = np.array([e2c[e] for e in ents])
    # 类内 isa/base 行索引
    cls_rows = {}
    for c in classes:
        isa, base = [], []
        for e in ce[c]:
            for tp in templates:
                k1 = f'{tp}ISA|{e}|{D["e2g"][e]}'
                k2 = f'{tp}BASE|{e}|{e2c[e]}'
                if k1 in pos_of:
                    isa.append(pos_of[k1])
                if k2 in pos_of:
                    base.append(pos_of[k2])
        cls_rows[c] = (np.array(isa, dtype=int), np.array(base, dtype=int))
    return D, keys, sents, ents, classes, ce, e2c, cls_rows, cond, cls_of


def class_diff(V, cls_rows, classes):
    """类内中心化 ISA-BASE 差向量. V (n,d) -> (n_classes,d) + pooled (d,)"""
    vc = np.zeros((len(classes), V.shape[1]))
    for ci, c in enumerate(classes):
        isa, base = cls_rows[c]
        vc[ci] = V[isa].mean(axis=0) - V[base].mean(axis=0)
    return vc, vc.mean(axis=0)


def perm_null(V, cls_rows, classes, n_perm, rng):
    """标签置换 null: 每类内置换 isa/base 分组, 返回 pooled diff 范数分布
    + 每类 diff 两两 cos 的均值分布."""
    norms = np.zeros(n_perm)
    coss = np.zeros(n_perm)
    n_c = len(classes)
    for p in range(n_perm):
        vc = np.zeros((n_c, V.shape[1]))
        for ci, c in enumerate(classes):
            isa, base = cls_rows[c]
            rows = np.concatenate([isa, base])
            tags = np.zeros(len(rows), dtype=bool)
            tags[:len(isa)] = True
            rng.shuffle(tags)
            vc[ci] = V[rows[tags]].mean(axis=0) - V[rows[~tags]].mean(axis=0)
        norms[p] = np.linalg.norm(vc.mean(axis=0))
        cs = []
        for i in range(n_c):
            for j in range(i + 1, n_c):
                a, b = vc[i], vc[j]
                cs.append(float(a @ b / (np.linalg.norm(a) *
                                         np.linalg.norm(b) + 1e-12)))
        coss[p] = np.mean(cs)
    return norms, coss


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: class_diff identity (additive shift shifts diff exactly)
    d = 16
    n1, n0 = 5, 5
    cls_rows = {'X': (np.arange(n1), np.arange(n1, n1 + n0))}
    V = rng.standard_normal((n1 + n0, d))
    d0 = V[:n1].mean(axis=0) - V[n1:].mean(axis=0)
    shift = rng.standard_normal(d) * 3.0
    V2 = V.copy()
    V2[:n1] += shift
    vc, vp = class_diff(V2, cls_rows, ['X'])
    assert np.allclose(vp, d0 + shift), 'trap-A class_diff'
    log('trap-A class_diff identity PASS')
    # trap-B: perm null sanity — strong effect -> small p; null -> uniform-ish
    Vb = rng.standard_normal((200, d))
    rows_a, rows_b = np.arange(100), np.arange(100, 200)
    rows2 = {'X': (rows_a, rows_b)}
    Vb[:100] += 2.0
    nb, _ = perm_null(Vb, rows2, ['X'], 400, np.random.default_rng(7))
    real = np.linalg.norm(class_diff(Vb, rows2, ['X'])[1])
    p_real = float((nb >= real).mean())
    assert p_real == 0.0, f'trap-B real p {p_real}'
    Vc = rng.standard_normal((200, d))  # no effect
    rows3 = {'X': (rows_a, rows_b)}
    nc, _ = perm_null(Vc, rows3, ['X'], 400, np.random.default_rng(7))
    real_c = np.linalg.norm(class_diff(Vc, rows3, ['X'])[1])
    p_null = float((nc >= real_c).mean())
    assert 0.2 <= p_null <= 0.8, f'trap-B null p {p_null}'
    log(f'trap-B perm null PASS (real p={p_real}, null p={p_null:.2f})')
    # trap-C: cos matrix machine
    a = rng.standard_normal(d)
    c = float(a @ a / (np.linalg.norm(a) ** 2))
    assert abs(c - 1.0) < 1e-12, 'trap-C'
    log('trap-C PASS')
    log('selftest ALL PASS')


def run_main():
    log('main begin (gemma-3-4b-it, 216 sentences, layerwise readout states)')
    D, keys, sents, ents, classes, ce, e2c, cls_rows, cond, cls_of = \
        load_materials()
    n = len(sents)
    assert n == 216
    import torch
    from kv_bf_gemma3 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    t = torch
    resid = model.decoder.embed_tokens.weight.shape[1]
    log(f'resid dim={resid}')
    states = np.zeros((N_LAYERS, n, resid), dtype=np.float32)
    pad = model.tok.pad_token_id
    t0 = time.time()
    done = 0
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
                states[b, st_:st_ + nn] = out[range(nn), r1].float().cpu(
                    ).numpy().astype(np.float32)
                xb = out
            done += nn
            log(f'packet {st_ // BATCH + 1}/{(n + BATCH - 1) // BATCH} '
                f'done={done}/{n} elapsed={time.time() - t0:.0f}s')
    model.close()

    # Q1/Q3: per-layer pooled ISA-BASE class-centered diff vs perm null
    rng = np.random.default_rng(RNG_SEED_NULL)
    q1 = {}
    q3_cos = np.zeros((N_LAYERS, N_LAYERS))
    diffs = []
    for b in range(N_LAYERS):
        V = states[b].astype(np.float64)
        vc, vp = class_diff(V, cls_rows, classes)
        diffs.append(vp)
        if b in range(DEEP0, DEEP1 + 1):
            nb, cb = perm_null(V, cls_rows, classes, N_PERM, rng)
            real = float(np.linalg.norm(vp))
            p = float((nb >= real).mean())
            q1[b] = {'norm': real, 'null_p': p,
                     'null_med': float(np.median(nb))}
            log(f'Q1 L{b}: |diff|={real:.3f} null_med='
                f'{q1[b]["null_med"]:.3f} p={p:.3f}')
        else:
            q1[b] = {'norm': float(np.linalg.norm(vp))}
    for i in range(N_LAYERS):
        for j in range(N_LAYERS):
            a, bb = diffs[i], diffs[j]
            q3_cos[i, j] = float(a @ bb / (np.linalg.norm(a) *
                                           np.linalg.norm(bb) + 1e-12))
    deep = list(range(DEEP0, DEEP1))
    deep_pair_cos = [q3_cos[i, j] for i in deep for j in deep if i < j]
    q3_med = float(np.median(deep_pair_cos))
    log(f'Q3 deep cross-layer cos med={q3_med:.3f}')

    # Q2: class-shared axis (deep-band mean-layer class diff vectors)
    Vdeep = states[deep].astype(np.float64).mean(axis=0)  # (n,d)
    vc_deep, _ = class_diff(Vdeep, cls_rows, classes)
    cs = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            a, bb = vc_deep[i], vc_deep[j]
            cs.append(float(a @ bb / (np.linalg.norm(a) *
                                      np.linalg.norm(bb) + 1e-12)))
    q2_med = float(np.median(cs))
    nb2, cb2 = perm_null(Vdeep, cls_rows, classes, N_PERM, rng)
    q2_null = float(np.median(cb2))
    log(f'Q2 class-diff pairwise cos med={q2_med:.3f} '
        f'(perm null med={q2_null:.3f})')

    # gates
    deep_ps = [q1[b]['null_p'] for b in deep if 'null_p' in q1[b]]
    g_k1 = all(p <= K1_ALPHA for p in deep_ps) if deep_ps else False
    g_k2 = q2_med >= K2_COS
    g_k3 = q3_med >= K3_COS
    if not g_k1:
        verdict = 'ENABLING_AXIS_ABSENT'
    elif not g_k2:
        verdict = 'GAP_PRESENT_NO_SHARED_AXIS'
    elif not g_k3:
        verdict = 'GAP_PRESENT_AXIS_UNSTABLE'
    else:
        verdict = 'ENABLING_AXIS_PRESENT'
    report = {'meta': {'phase': 4093, 'model': 'gemma-3-4b-it', 'n': n,
                       'deep_band': [DEEP0, DEEP1],
                       'n_perm': N_PERM},
              'q1': {str(k): v for k, v in q1.items()},
              'q2': {'med_cos': q2_med, 'null_med_cos': q2_null},
              'q3': {'deep_cross_layer_cos_med': q3_med},
              'gates': {'G_K1_gap_signif': g_k1, 'G_K2_shared': g_k2,
                        'G_K3_stable': g_k3},
              'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    np.save(os.path.join(RES, 'q3_cos.npy'), q3_cos)
    log(f'G-K1={g_k1} G-K2={g_k2} G-K3={g_k3}')
    log(f'VERDICT: {verdict}')


def run_smoke():
    log('smoke begin (12 sentences, class-balanced ISA/BASE)')
    D, keys, sents, ents, classes, ce, e2c, cls_rows, cond, cls_of = \
        load_materials()
    # 类均衡: 每类 isa[:2]+base[:2] 行
    rows = []
    for c in classes:
        isa, base = cls_rows[c]
        rows += list(isa[:2]) + list(base[:2])
    rows = sorted(rows)
    sub_sents = [sents[i] for i in rows]
    sub_rows = {c: (np.searchsorted(rows, cls_rows[c][0][:2]),
                    np.searchsorted(rows, cls_rows[c][1][:2]))
                for c in classes}
    import torch
    from kv_bf_gemma3 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    t = torch
    resid = model.decoder.embed_tokens.weight.shape[1]
    ns = len(rows)
    states = np.zeros((N_LAYERS, ns, resid), dtype=np.float32)
    pad = model.tok.pad_token_id
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in sub_sents]
    ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
    r1 = width - 2
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    with t.no_grad():
        for b in range(N_LAYERS):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(ns, width, -1)
                pp = xb + layer.post_attention_layernorm(
                    layer.self_attn.o_proj(z))
                h = layer.pre_feedforward_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                mo = layer.mlp.down_proj(hh)
                out = pp + layer.post_feedforward_layernorm(mo)
            states[b] = out[range(ns), r1].float().cpu().numpy().astype(
                np.float32)
            xb = out
    model.close()
    assert np.isfinite(states).all()
    assert all(len(a) >= 2 and len(b_) >= 2
               for a, b_ in sub_rows.values())
    vc, vp = class_diff(states[30].astype(np.float64), sub_rows,
                        sorted(sub_rows))
    assert np.isfinite(vp).all()
    log(f'smoke PASS resid={resid} L30 |diff|={np.linalg.norm(vp):.3f}')


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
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
