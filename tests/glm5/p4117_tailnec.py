# P4117 qwen L34 尾部交替单元必要性检验: 增强(enhance)镜像 + unit5220 单点臂向
# 背景: P4114 FUNCTIONAL_ARM_SPECIALIZED (消融充分性: tail 消融 KL≫rand,
# 臂向 rho=0.5635 超 null)。消融有害≠必要: 需要剂量方向证据。
# 方法: 同一选择协议 (anchor z=22.90, rho=-0.6322) 复现后, 在 L34 r1 位对
# tail/core/rand 单元做增强 (hh *= alpha, alpha=2/4):
#   条件: baseline / tail_enh2 / tail_enh4 / core_enh4 / rand_enh4×3 /
#         top5 focus unit (abl + enh2 各一遍, 逐句 cos(Δlogit_abl, Δlogit_enh)) /
#         unit5220_enh4 / rand_single_enh2×5 (中性对照, pool=全-tail-core)
# 门 (预注册):
#   G-N1 剂量泛化: med KL(tail_enh4) > max med KL(rand_enh4×3)
#   G-N2 组级臂镜像: A_enh=mean(KL_h1-KL_h2 | tail_enh4) 与 A_abl=-0.018
#        (P4114 冻结值) 同号, 且 |A_enh| > max|A| rand_enh4
#   G-N3 unit5220 单点: (a) enh2 臂不对称 sign == abl sign == kk_h1-kk_h2 sign
#        (全负); (b) med KL(enh2) > max med KL(rand_single_enh2×5);
#        (c) med cos(ablΔ, enh2Δ) < 0 且 < min 交叉失配对照 (v≠u 的 cos)
#   G-N4 剂量单调: med KL(tail_enh4) > med KL(tail_enh2) (报告门)
# 判决: NECESSITY_CONFIRMED (N1&N2&N3) / DOSE_MIRROR_ONLY (N1&N2) /
#       DOSE_ONLY (N1) / FAIL
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4089_qnormre as P89          # noqa: E402
import p4084_qwrite as P84           # noqa: E402
import p4094_neuronlist as P94       # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4117_tailnec')
TOPK = 50
NORM34_Z_ANCHOR = 22.90
ANCH_TOL = 0.3
RHO_TAIL_REF = -0.6322
RHO_TOL = 0.05
A_ABL_REF = -0.01801


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def select_tail(kk_full, kk_h1, kk_h2, topk=TOPK):
    set_full = P94.topk_set(kk_full, topk)
    core = P94.topk_set(kk_h1, topk) & P94.topk_set(kk_h2, topk)
    return sorted(core), sorted(set_full - core)


def kl_pq(p, q):
    pc = np.clip(p, 1e-12, None)
    qc = np.clip(q, 1e-12, None)
    return float((pc * (np.log(pc) - np.log(qc))).sum())


def forward_batch(model, sents_chunk, zero_units=None, scale_units=None,
                  alpha=1.0):
    """P4114 同款三明治前向; scale_units: r1 位 L34 中间激活 *= alpha."""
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
                    ar = t.arange(nn, device='cuda')
                    if zero_units is not None:
                        zi = t.as_tensor(zero_units, device='cuda')
                        rows = hh[ar, r1_t]
                        rows[:, zi] = 0.0
                        hh = hh.clone()
                        hh[ar, r1_t] = rows
                    if scale_units is not None and alpha != 1.0:
                        zi = t.as_tensor(scale_units, device='cuda')
                        rows = hh[ar, r1_t]
                        rows[:, zi] = rows[:, zi] * alpha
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
    # trap-A: 缩放算术手例
    hh = np.array([[1.0, 2.0], [3.0, 4.0]])
    hh2 = hh.copy()
    hh2[:, [1]] = hh2[:, [1]] * 2.0
    assert np.allclose(hh2, [[1, 4], [3, 8]])
    # 缩放不改变其他列
    assert hh2[:, 0].tolist() == [1.0, 3.0]
    log('trap-A scale arithmetic PASS')
    # trap-B: KL + cos 手例
    p = np.array([[0.6, 0.4]]); q = np.array([[0.3, 0.7]])
    assert kl_pq(p, q) > 0.15
    a = np.array([1.0, 0.0]); b = np.array([-1.0, 0.0])
    assert np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) == -1.0
    log('trap-B KL/cos PASS')
    # trap-C: P4114 报告冻结值可得
    r = json.load(open(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                    'p4114_tailfunc', 'report_main.json'),
                       encoding='utf-8'))
    tail = r['anchor']['tail_units']
    pu = r['per_unit']
    assert len(tail) == 24 and str(5220) in pu
    u5220 = pu['5220']
    assert np.sign(u5220['kk_h1'] - u5220['kk_h2']) == np.sign(
        u5220['kl_h1_mean'] - u5220['kl_h2_mean']) == -1, u5220
    A_abl = float(np.mean([pu[str(u)]['kl_h1_mean'] - pu[str(u)]['kl_h2_mean']
                           for u in tail]))
    assert abs(A_abl - A_ABL_REF) < 1e-4, A_abl
    log(f'trap-C P4114 frozen A_abl={A_abl:.5f} unit5220 arm-consistent PASS')
    # trap-D: 材料
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    assert len(keys) == 216 and len(classes) == 12
    arms = sorted({P84.arm_of(k) for k in keys})
    assert len(arms) == 3
    log('trap-D materials PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (8 句, tail 前 4 单元 enh2 必须改变输出)')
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
    _, lg, _ = forward_batch(model, sents)
    _, lg2, _ = forward_batch(model, sents, scale_units=list(range(4)),
                              alpha=2.0)

    def softmax(x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    kls = [kl_pq(softmax(lg[i:i + 1]), softmax(lg2[i:i + 1]))
           for i in range(len(sel))]
    log(f'smoke KL(enh2 units0-3): med={np.median(kls):.5f} '
        f'max={max(kls):.5f}')
    assert np.median(kls) > 0, 'intervention must change output'
    log('smoke PASS')


def run_main():
    log('main begin (baseline + 22 干预条件)')
    from kv_bf_qwen14 import Engine
    from scipy.stats import spearmanr
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()

    def keyfmt(a, cond, e, c):
        return (f'{a}ISA|{e}|{c2g[e]}' if cond == 'ISA'
                else f'{a}BASE|{e}|{e2c[e]}')

    pos_of = {k: i for i, k in enumerate(keys)}
    arms = sorted({P84.arm_of(k) for k in keys})
    h1, h2 = arms[0::2], arms[1::2]
    sents = [m['sentences'][k] for k in keys]
    arm_is_h1 = np.array([P84.arm_of(k) in h1 for k in keys])
    u, M, _ = P84.load_axis()
    model = Engine()
    n = len(sents)

    # ---- baseline + 选择锚复现 (P4114 协议) ----
    hh34 = np.zeros((n, model.inter), dtype=np.float16)
    base_logits = np.zeros((n, 151936), dtype=np.float32)
    t0 = time.time()
    for st_ in range(0, n, P84.BATCH):
        ch = sents[st_:st_ + P84.BATCH]
        hh, lg, _ = forward_batch(model, ch)
        hh34[st_:st_ + len(ch)] = hh
        base_logits[st_:st_ + len(ch)] = lg
        log(f'baseline {st_ // P84.BATCH + 1}/'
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
    kk_h1 = P94.kk_of(dhb_half(h1), wd_u)
    kk_h2 = P94.kk_of(dhb_half(h2), wd_u)
    kk_full = P94.kk_of(dhb_half(arms), wd_u)
    core, tail = select_tail(kk_full, kk_h1, kk_h2)
    rho_tail = float(spearmanr(kk_h1[tail], kk_h2[tail]).statistic)
    log(f'core={len(core)} tail={len(tail)} rho={rho_tail:.4f}')
    assert len(tail) == 24 and rho_tail < -0.55, 'selection anchor'

    # rand 组复用 P4114 同一 seed 与抽取次序
    rng2 = np.random.default_rng(4114)
    n_units = hh34.shape[1]
    pool = [i for i in range(n_units) if i not in set(tail)]
    rand_sets = [sorted(rng2.choice(pool, len(tail), replace=False)
                        .tolist()) for _ in range(10)]
    # 中性单单元对照池: 排除 tail 与 core
    neutral = [i for i in pool if i not in set(core)]
    rng7 = np.random.default_rng(4117)
    rand_singles = sorted(rng7.choice(neutral, 5, replace=False).tolist())

    # focus top5 来自 P4114 冻结报告
    rep = json.load(open(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                      'p4114_tailfunc',
                                      'report_main.json'), encoding='utf-8'))
    pu = rep['per_unit']
    focus = sorted(tail, key=lambda u_: -(pu[str(u_)]['kl_h1_mean'] +
                                          pu[str(u_)]['kl_h2_mean']))[:5]
    log(f'focus top5={focus} rand_singles={rand_singles}')

    def softmax(x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    base_p = softmax(base_logits)
    kl_res = {}
    # 断点续跑: 已完成条件从 checkpoint 恢复 (确定性: 同 seed 同 baseline)
    ckpt_path = os.path.join(RES, 'ckpt_kl.npz')
    ckpt = {}
    if os.path.exists(ckpt_path):
        z = np.load(ckpt_path)
        ckpt = {k: z[k] for k in z.files}
        log(f'checkpoint resumed: {sorted(ckpt.keys())}')
    t1 = time.time()
    done = 0

    def run_cond(name, keep_logits=False, **kw):
        nonlocal done
        if name in ckpt:
            kl_res[name] = ckpt[name]
            done += 1
            log(f'cond {done} {name}: resumed from checkpoint')
            return None
        kl_v = np.zeros(n)
        lg_store = None
        for st_ in range(0, n, P84.BATCH):
            ch = sents[st_:st_ + P84.BATCH]
            _, lg2, _ = forward_batch(model, ch, **kw)
            q = softmax(lg2)
            for r in range(len(ch)):
                kl_v[st_ + r] = kl_pq(base_p[st_ + r:st_ + r + 1],
                                      q[r:r + 1])
            if keep_logits:
                if lg_store is None:
                    lg_store = np.zeros((n, lg2.shape[1]), dtype=np.float32)
                lg_store[st_:st_ + len(ch)] = lg2
        kl_res[name] = kl_v
        ckpt[name] = kl_v
        np.savez_compressed(ckpt_path, **ckpt)
        done += 1
        el = time.time() - t1
        log(f'cond {done} {name}: KL med={np.median(kl_v):.4f} '
            f'h1={kl_v[arm_is_h1].mean():.4f} '
            f'h2={kl_v[~arm_is_h1].mean():.4f} elapsed={el:.0f}s')
        return lg_store

    # 干预条件
    run_cond('tail_enh2', scale_units=tail, alpha=2.0)
    run_cond('tail_enh4', scale_units=tail, alpha=4.0)
    run_cond('core_enh4', scale_units=core, alpha=4.0)
    for i in range(3):
        run_cond(f'rand{i}_enh4', scale_units=rand_sets[i], alpha=4.0)
    # focus units: abl 与 enh2 成对, 保留 Δlogit
    dlog = {}
    for u_ in focus:
        lg_abl = run_cond(f'unit{u_}_abl', zero_units=[u_], keep_logits=True)
        lg_enh = run_cond(f'unit{u_}_enh2', scale_units=[u_], alpha=2.0,
                          keep_logits=True)
        dlog[u_] = (base_logits - lg_abl, lg_enh - base_logits)
    run_cond('unit5220_enh4', scale_units=[5220], alpha=4.0)
    for u_ in rand_singles:
        run_cond(f'rsingle{u_}_enh2', scale_units=[u_], alpha=2.0)

    # ---- 门 ----
    med = {k: float(np.median(v)) for k, v in kl_res.items()}
    g_n1 = med['tail_enh4'] > max(med[f'rand{i}_enh4'] for i in range(3))
    log(f"G-N1 dose: tail_enh4={med['tail_enh4']:.4f} "
        f"rand_max={max(med[f'rand{i}_enh4'] for i in range(3)):.4f} "
        f'pass={g_n1}')

    A_enh = float(kl_res['tail_enh4'][arm_is_h1].mean() -
                  kl_res['tail_enh4'][~arm_is_h1].mean())
    A_rands = [float(kl_res[f'rand{i}_enh4'][arm_is_h1].mean() -
                     kl_res[f'rand{i}_enh4'][~arm_is_h1].mean())
               for i in range(3)]
    g_n2 = (np.sign(A_enh) == np.sign(A_ABL_REF) and
            abs(A_enh) > max(abs(a_) for a_ in A_rands))
    log(f'G-N2 mirror: A_enh={A_enh:+.4f} (ref {A_ABL_REF:+.4f}) '
        f'rand={["+%.4f" % a_ for a_ in A_rands]} pass={g_n2}')

    # G-N3 unit5220
    u0 = 5220
    a_enh_5220 = float(kl_res[f'unit{u0}_enh2'][arm_is_h1].mean() -
                       kl_res[f'unit{u0}_enh2'][~arm_is_h1].mean())
    kk_sign = np.sign(pu[str(u0)]['kk_h1'] - pu[str(u0)]['kk_h2'])
    abl_sign = np.sign(pu[str(u0)]['kl_h1_mean'] - pu[str(u0)]['kl_h2_mean'])
    enh_sign = np.sign(a_enh_5220)
    med_rsingle = [med[f'rsingle{u_}_enh2'] for u_ in rand_singles]
    g_n3b = med[f'unit{u0}_enh2'] > max(med_rsingle)
    # (c) cos: ablΔ 与 enhΔ 同单元应为负 (贡献方向一致, 去除与加倍反向)
    cos_same = {}
    cos_cross = []
    for u_ in focus:
        da, de = dlog[u_]
        cn = np.linalg.norm(da, axis=1) * np.linalg.norm(de, axis=1)
        ok = cn > 1e-9
        cos_same[u_] = float(np.median(
            (da[ok] * de[ok]).sum(axis=1) / cn[ok]))
    for u_ in focus:
        for v_ in focus:
            if u_ == v_:
                continue
            da = dlog[u_][0]
            de = dlog[v_][1]
            cn = np.linalg.norm(da, axis=1) * np.linalg.norm(de, axis=1)
            ok = cn > 1e-9
            cos_cross.append(float(np.median(
                (da[ok] * de[ok]).sum(axis=1) / cn[ok])))
    g_n3c = cos_same[u0] < 0 and cos_same[u0] < min(cos_cross)
    g_n3 = (kk_sign == abl_sign == enh_sign == -1) and g_n3b and g_n3c
    log(f'G-N3 unit5220: kk_sign={kk_sign:.0f} abl_sign={abl_sign:.0f} '
        f'enh_sign={enh_sign:.0f} medKL_enh2={med[f"unit{u0}_enh2"]:.4f} '
        f'rsingle_max={max(med_rsingle):.4f} '
        f'cos_same={cos_same[u0]:.3f} cos_cross_min={min(cos_cross):.3f} '
        f'pass={g_n3}')
    g_n4 = med['tail_enh4'] > med['tail_enh2']
    log(f"G-N4 monotone: enh4={med['tail_enh4']:.4f} "
        f"enh2={med['tail_enh2']:.4f} pass={g_n4}")

    if g_n1 and g_n2 and g_n3:
        verdict = 'NECESSITY_CONFIRMED'
    elif g_n1 and g_n2:
        verdict = 'DOSE_MIRROR_ONLY'
    elif g_n1:
        verdict = 'DOSE_ONLY'
    else:
        verdict = 'FAIL'
    report = {
        'meta': {'phase': 4117, 'model': 'qwen3-14b', 'layer': 34,
                 'A_abl_ref': A_ABL_REF},
        'anchor': {'n_core': len(core), 'n_tail': len(tail),
                   'rho_tail': rho_tail, 'tail_units': tail,
                   'focus': focus, 'rand_singles': rand_singles},
        'gates': {'G_N1_dose': g_n1, 'G_N2_group_mirror': g_n2,
                  'G_N3_unit5220': g_n3,
                  'G_N3_detail': {'kk_sign': int(kk_sign),
                                  'abl_sign': int(abl_sign),
                                  'enh_sign': int(enh_sign),
                                  'g_n3b': g_n3b, 'g_n3c': g_n3c,
                                  'cos_same': cos_same,
                                  'cos_cross_med': float(
                                      np.median(cos_cross))},
                  'G_N4_monotone': g_n4},
        'arm_asym': {'A_enh_tail4': A_enh, 'A_rand_enh4': A_rands},
        'condition_medKL': med,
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
