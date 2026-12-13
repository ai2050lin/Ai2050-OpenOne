# P4114 qwen L34 尾部交替单元功能意义: GPU 消融 (ISA/BASE 类判别臂)
# 背景: P4103 TRUE_ALTERNATION — L34 MLP 尾部 24 单元 (full 榜内 - h1∩h2
# 核心) 跨臂 kk 秩相关 rho=-0.63 (置换 null p=0.000)。功能意义未明:
# 这些单元是 (a) 功能性臂特异计算 (互补交替=分工) 还是 (b) 无因果作用
# 的读出端统计残留。
# 方法: 复现 P4103 选择 (anchor z=22.90±0.3, rho=-0.6322±0.05), 然后
# GPU 消融 L34 r1 位的 MLP 中间激活:
#   条件 = tail24 / core26 / rand24×10 / per-unit×24 (仅尾单元)
# 指标: KL(p_base||p_abl) @ r1 (全词表 fp32)、top1 翻转率、类差分
# margin 存活率 (baseline final-state dhb 方向投影)。
# 门:
#   G-F1 功能性: med KL(tail) > max(med KL(rand×10))
#   G-F2 臂特异分工: spearman(kk_h1-kk_h2, KL_h1-KL_h2) over 24 units
#        >= 0.3 且配对置换 p<0.05
#   G-F3 sanity: med KL(core) >= med KL(tail)
# 判决: FUNCTIONAL_ARM_SPECIALIZED / FUNCTIONAL_NONSELECTIVE / INERT
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4089_qnormre as P89          # noqa: E402  (SEED, N_LAYERS)
import p4084_qwrite as P84           # noqa: E402
import p4094_neuronlist as P94       # noqa: E402  (kk_of/topk_set)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4114_tailfunc')
TOPK = 50
N_RAND_SETS = 10
N_PERM_F2 = 200
NORM34_Z_ANCHOR = 22.90
ANCH_TOL = 0.3
RHO_TAIL_REF = -0.6322
RHO_TOL = 0.05
G_F2_MIN = 0.3


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def select_tail(kk_full, kk_h1, kk_h2, topk=TOPK):
    """P4096/P4103 同一选择流程."""
    set_full = P94.topk_set(kk_full, topk)
    core = P94.topk_set(kk_h1, topk) & P94.topk_set(kk_h2, topk)
    return sorted(core), sorted(set_full - core)


def kl_pq(p, q):
    """KL(p||q), p/q (n,V) fp32, 已 log-softmax 化的输入更稳; 这里输入
    概率, clip 防零."""
    pc = np.clip(p, 1e-12, None)
    qc = np.clip(q, 1e-12, None)
    return float((pc * (np.log(pc) - np.log(qc))).sum())


def forward_batch(model, sents_chunk, zero_units=None):
    """P89 三明治前向 (可选 L34 r1 位消融). 返回:
    hh34 (n,inter) fp16, logits_r1 (n,V) fp32 (numpy), fin_r1 (n,H) fp32."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    t = torch
    nn = len(sents_chunk)
    pad = model.tok.pad_token_id
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in sents_chunk]
    ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
    assert bool(vb[:, width - 1].all()) and bool(
        vb[:, width - 2].all()), 'tail cols'
    r1 = width - 2
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        r1_t = t.full((nn,), r1, device='cuda')
        hh34_out = None
        for b in range(P89.N_LAYERS):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(nn, width, -1)
                ao = layer.self_attn.o_proj(z)
                pp = xb + ao
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                if b == 34:
                    hh34_out = hh[range(nn), r1].float().cpu().numpy() \
                        .astype(np.float16)
                    if zero_units is not None:
                        zi = t.as_tensor(zero_units, device='cuda')
                        ar = t.arange(nn, device='cuda')
                        rows = hh[ar, r1_t]
                        rows[:, zi] = 0.0
                        hh = hh.clone()
                        hh[ar, r1_t] = rows
                mo = layer.mlp.down_proj(hh)
                xb = pp + mo
        fin = xb[t.arange(nn, device='cuda'), r1_t].float()
        hn = model.decoder.norm(
            fin.to(model.decoder.norm.weight.dtype))
        logits = model.model.lm_head(hn).float()
    assert hh34_out is not None, 'L34 hh not captured'
    return hh34_out, logits.cpu().numpy(), fin.float().cpu().numpy()


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(4114)
    # trap-A: kk_of 语义手例
    dhb = np.array([[2.0, -1.0], [0.0, 3.0]])
    g = np.array([0.5, -2.0])
    kk = P94.kk_of(dhb, g)
    assert np.allclose(kk, [np.abs(2 * .5) + np.abs(0 * .5),
                            np.abs(-1 * -2) + np.abs(3 * -2)]), kk
    log('trap-A kk_of hand example PASS')
    # trap-B: select_tail 拓扑
    n = 200
    base = rng.standard_normal(n)
    kk1 = np.abs(base); kk2 = np.abs(base) + rng.normal(0, .01, n)
    kf = np.abs(rng.standard_normal(n))
    core, tail = select_tail(kf, kk1, kk2)
    assert set(core).isdisjoint(tail) and len(tail) > 0
    log(f'trap-B select_tail core={len(core)} tail={len(tail)} PASS')
    # trap-C: KL 手例
    p = np.array([0.5, 0.5]); q = np.array([0.9, 0.1])
    klc = kl_pq(p, q)
    assert klc > 0.4, klc
    assert kl_pq(p, p.copy()) < 1e-9
    log(f'trap-C KL hand example={klc:.3f} PASS')
    # trap-D: 材料结构
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    assert len(keys) == 216 and len(classes) == 12, (len(keys), classes)
    assert all(len(v) == 3 for v in ce.values())
    arms = sorted({P84.arm_of(k) for k in keys})
    assert len(arms) == 3, arms
    h1, h2 = arms[0::2], arms[1::2]

    def keyfmt(a, cond, e, c):
        return (f'{a}ISA|{e}|{c2g[e]}' if cond == 'ISA'
                else f'{a}BASE|{e}|{e2c[e]}')
    n1 = sum(1 for k in keys if P84.arm_of(k) in h1)
    assert n1 == 144 and len(keys) - n1 == 72, n1  # P4103 原协议非对称切分
    for k in keys[:5]:
        assert keyfmt(P84.arm_of(k), 'ISA' if 'ISA' in k else 'BASE',
                      k.split('|')[1], k.split('|')[2]) == k, k
    log(f'trap-D materials arms={arms} h1/h2={len(h1)}/{len(h2)} PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (8 sentences, 完整 ISA/BASE×2类×2臂)')
    from kv_bf_qwen14 import Engine
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    pos_of = {k: i for i, k in enumerate(keys)}
    arms = sorted({P84.arm_of(k) for k in keys})
    sel = []
    for a in arms[:2]:
        for cond in ('ISA', 'BASE'):
            for c in classes[:2]:
                e = ce[c][0]
                sel.append(pos_of[f'{a}{cond}|{e}|' +
                                  (c2g[e] if cond == 'ISA' else e2c[e])])
    sents = [m['sentences'][keys[i]] for i in sel]
    model = Engine()
    hh, lg, fin = forward_batch(model, sents)
    assert np.isfinite(lg).all() and np.isfinite(hh.astype(np.float32)).all()
    hh2, lg2, _ = forward_batch(model, sents,
                                zero_units=list(range(24)))
    p = np.exp(lg - lg.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    q = np.exp(lg2 - lg2.max(axis=1, keepdims=True))
    q /= q.sum(axis=1, keepdims=True)
    kls = [kl_pq(p[i:i + 1], q[i:i + 1]) for i in range(len(sel))]
    log(f'smoke KL(0-23 zeroed): med={np.median(kls):.4f} '
        f'max={max(kls):.4f}')
    assert np.median(kls) > 0, 'smoke: intervention must change output'
    log('smoke PASS')


def run_main():
    log('main begin (qwen3-14b 216 句; baseline + 37 消融条件)')
    from kv_bf_qwen14 import Engine
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()

    def keyfmt(a, cond, e, c):
        return (f'{a}ISA|{e}|{c2g[e]}' if cond == 'ISA'
                else f'{a}BASE|{e}|{e2c[e]}')

    pos_of = {k: i for i, k in enumerate(keys)}
    arms = sorted({P84.arm_of(k) for k in keys})
    h1, h2 = arms[0::2], arms[1::2]
    sents = [m['sentences'][k] for k in keys]
    arm_is_h1 = np.array([P84.arm_of(k) in h1 for k in keys])
    isa_mask = np.array(['ISA' in k.split('|')[0] for k in keys])
    u, M, _ = P84.load_axis()
    model = Engine()

    # ---- baseline 前向 + kk 复现 (P4103 锚) ----
    n = len(sents)
    hh34 = np.zeros((n, model.inter), dtype=np.float16)
    base_logits = np.zeros((n, model.model.lm_head.out_features
                            if hasattr(model.model.lm_head, 'out_features')
                            else 151936), dtype=np.float32)
    fin_all = np.zeros((n, model.width), dtype=np.float32)
    t0 = time.time()
    for st_ in range(0, n, P84.BATCH):
        ch = sents[st_:st_ + P84.BATCH]
        hh, lg, fin = forward_batch(model, ch)
        hh34[st_:st_ + len(ch)] = hh
        base_logits[st_:st_ + len(ch)] = lg
        fin_all[st_:st_ + len(ch)] = fin
        log(f'baseline packet {st_ // P84.BATCH + 1}/'
            f'{(n + P84.BATCH - 1) // P84.BATCH} '
            f'elapsed={time.time() - t0:.0f}s')
    hn34 = (hh34 / np.linalg.norm(hh34.astype(np.float64), axis=1,
                                   keepdims=True)).astype(np.float16)

    def dhb_half(arm_set):
        dhb = np.zeros((len(classes), hn34.shape[1]))
        for ci, c in enumerate(classes):
            isa, base = [], []
            for e in ce[c]:
                for a in arm_set:
                    isa.append(pos_of[keyfmt(a, 'ISA', e, c)])
                    base.append(pos_of[keyfmt(a, 'BASE', e, c)])
            dhb[ci] = hn34[isa].astype(np.float64).mean(axis=0) - \
                hn34[base].astype(np.float64).mean(axis=0)
        return dhb

    # wd[34] 权重读出 (P89 同 seed 随机方向)
    import torch
    rng = np.random.default_rng(P89.SEED)
    ut = torch.from_numpy(np.ascontiguousarray(
        np.asarray(u, dtype=np.float32))).cuda()
    vd = rng.standard_normal((P84.N_RANDDIR, u.shape[0]))
    vd = vd / np.linalg.norm(vd, axis=1, keepdims=True)
    vt = [torch.from_numpy(np.ascontiguousarray(vd[r].astype(np.float32)))
          .cuda() for r in range(P84.N_RANDDIR)]
    with model.block(34) as layer, torch.no_grad():
        w = layer.mlp.down_proj.weight.to(torch.float32)
        wd_u = (w.t() @ ut).cpu().numpy()
        wd_rand = np.stack([(w.t() @ v).cpu().numpy()
                            for v in vt])

    kk_h1 = P94.kk_of(dhb_half(h1), wd_u)
    kk_h2 = P94.kk_of(dhb_half(h2), wd_u)
    dhb_full = dhb_half(arms)
    z_norm34 = P84.neuron_conc(wd_u, wd_rand, dhb_full)
    log(f"anchor z={z_norm34['z']:.2f} (ref {NORM34_Z_ANCHOR})")
    assert abs(z_norm34['z'] - NORM34_Z_ANCHOR) < ANCH_TOL, 'anchor'
    kk_full = P94.kk_of(dhb_full, wd_u)
    core, tail = select_tail(kk_full, kk_h1, kk_h2)
    log(f'core={len(core)} tail={len(tail)} (P4103 ref 26/24)')
    from scipy.stats import spearmanr
    rho_tail = float(spearmanr(kk_h1[tail], kk_h2[tail]).statistic)
    log(f'tail rho={rho_tail:.4f} (ref {RHO_TAIL_REF})')
    assert abs(rho_tail - RHO_TAIL_REF) < RHO_TOL, 'rho reproduce'

    # baseline final-state 类差分方向 (margin 存活指标)
    fin_n = fin_all / np.linalg.norm(fin_all, axis=1, keepdims=True)
    dhb_fin = np.zeros((len(classes), fin_n.shape[1]))
    for ci, c in enumerate(classes):
        isa, base = [], []
        for e in ce[c]:
            for a in arms:
                isa.append(pos_of[keyfmt(a, 'ISA', e, c)])
                base.append(pos_of[keyfmt(a, 'BASE', e, c)])
        dhb_fin[ci] = fin_n[isa].astype(np.float64).mean(axis=0) - \
            fin_n[base].astype(np.float64).mean(axis=0)
    dfin_u = dhb_fin / np.linalg.norm(dhb_fin, axis=1, keepdims=True)
    cls_of = np.array([sorted(classes).index(e2c[k.split('|')[1]])
                       for k in keys])
    proj_base = np.einsum('ij,ij->i', fin_n,
                          dfin_u[cls_of]) * np.where(isa_mask, 1, -1)

    # ---- 消融条件 ----
    rng2 = np.random.default_rng(4114)
    n_units = hh34.shape[1]
    pool = [i for i in range(n_units) if i not in set(tail)]
    rand_sets = [sorted(rng2.choice(pool, len(tail), replace=False)
                        .tolist()) for _ in range(N_RAND_SETS)]
    conds = [('tail', tail)] + [('core', core)] + \
        [(f'rand{i}', rs) for i, rs in enumerate(rand_sets)] + \
        [(f'unit{u_}', [u_]) for u_ in tail]
    log(f'conditions: {len(conds)}')

    def softmax(lg):
        e = np.exp(lg - lg.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    base_p = softmax(base_logits)
    kl_res = {}
    margin_res = {}
    flip_res = {}
    t1 = time.time()
    done = 0
    for name, units in conds:
        kl_v = np.zeros(n)
        fin_c = np.zeros((n, model.width), dtype=np.float32)
        for st_ in range(0, n, P84.BATCH):
            ch = sents[st_:st_ + P84.BATCH]
            _, lg2, fin = forward_batch(model, ch, zero_units=units)
            q = softmax(lg2)
            for r in range(len(ch)):
                kl_v[st_ + r] = kl_pq(base_p[st_ + r:st_ + r + 1],
                                      q[r:r + 1])
            fin_c[st_:st_ + len(ch)] = fin
        fin_cn = fin_c / np.linalg.norm(fin_c, axis=1, keepdims=True)
        proj_abl = np.einsum('ij,ij->i', fin_cn, dfin_u[cls_of]) * \
            np.where(isa_mask, 1, -1)
        kl_res[name] = kl_v
        margin_res[name] = float((np.abs(proj_abl) -
                                  np.abs(proj_base)).mean())
        done += 1
        el = time.time() - t1
        eta = el / done * (len(conds) - done)
        log(f'cond {done}/{len(conds)} {name}: KL med={np.median(kl_v):.4f} '
            f'mean={kl_v.mean():.4f} margin_d={margin_res[name]:+.4f} '
            f'elapsed={el:.0f}s eta={eta:.0f}s')

    # ---- 门 ----
    med_tail = float(np.median(kl_res['tail']))
    med_core = float(np.median(kl_res['core']))
    med_rands = [float(np.median(kl_res[f'rand{i}']))
                 for i in range(N_RAND_SETS)]
    g_f1 = med_tail > max(med_rands)
    p_f1 = float((np.array(med_rands) >= med_tail).mean())
    log(f'G-F1: med tail={med_tail:.4f} med core={med_core:.4f} '
        f'rand max={max(med_rands):.4f} p={p_f1:.3f} pass={g_f1}')

    kld = []
    for u_ in tail:
        kv = kl_res[f'unit{u_}']
        kld.append(kv[arm_is_h1].mean() - kv[~arm_is_h1].mean())
    kld = np.array(kld)
    rho_f2 = float(spearmanr(kk_h1[tail] - kk_h2[tail], kld).statistic)
    rng3 = np.random.default_rng(4114)
    null_r2 = []
    for _ in range(N_PERM_F2):
        null_r2.append(float(spearmanr(
            kk_h1[tail] - kk_h2[tail],
            kld[rng3.permutation(len(tail))]).statistic))
    null_r2 = np.array(null_r2)
    p_f2 = float((null_r2 <= rho_f2).mean())
    g_f2 = (rho_f2 >= G_F2_MIN) and (p_f2 < 0.05)
    log(f'G-F2: rho={rho_f2:.3f} null mean={null_r2.mean():.3f} '
        f'p={p_f2:.3f} pass={g_f2}')
    g_f3 = med_core >= med_tail
    log(f'G-F3: core>=tail {g_f3}')

    if g_f1 and g_f2:
        verdict = 'FUNCTIONAL_ARM_SPECIALIZED'
    elif g_f1:
        verdict = 'FUNCTIONAL_NONSELECTIVE'
    else:
        verdict = 'INERT'
    report = {
        'meta': {'phase': 4114, 'model': 'qwen3-14b', 'layer': 34,
                 'n_conds': len(conds), 'n_rand_sets': N_RAND_SETS},
        'anchor': {'norm34_z': z_norm34['z'], 'rho_tail': rho_tail,
                   'n_core': len(core), 'n_tail': len(tail),
                   'tail_units': tail, 'core_units': core},
        'gates': {'G_F1_functional': {'med_tail': med_tail,
                                      'med_core': med_core,
                                      'med_rand_max': max(med_rands),
                                      'p': p_f1, 'pass': g_f1},
                  'G_F2_arm_special': {'rho': rho_f2,
                                       'null_mean': float(null_r2.mean()),
                                       'p': p_f2, 'pass': g_f2},
                  'G_F3_core_ge_tail': g_f3},
        'per_unit': {str(u_): {'kk_h1': float(kk_h1[u_]),
                               'kk_h2': float(kk_h2[u_]),
                               'kl_h1_mean': float(
                                   kl_res[f'unit{u_}'][arm_is_h1].mean()),
                               'kl_h2_mean': float(
                                   kl_res[f'unit{u_}'][~arm_is_h1].mean())}
                     for u_ in tail},
        'condition_medKL': {k: float(np.median(v)) for k, v in
                            kl_res.items() if not k.endswith('_top1flip')},
        'margin_delta': margin_res,
        'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT: {verdict}')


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
