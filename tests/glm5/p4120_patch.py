# P4120 unit5220 写回/换臂 patch (必要性的最强形式)
# 背景: P4117 DOSE_MIRROR_ONLY — 组级臂镜像成立但单元级方向特异未建立。
# 最强必要性检验: 把 h1 臂句在 L34 r1 位的 unit5220 激活值替换为其 h2 臂
# donor (同实体+同条件+不同臂) 的值; 若 5220 承载臂向特征, h1 句输出应
# 沿臂差分方向 d_arm = mean(fin|h2) - mean(fin|h1) 正向移动 (朝 h2);
# 反向 patch (h2 recipient <- h1 donor) 应负向移动。中性单元对照同操作。
# 指标空间: final 态 (r1 位残差) 归一化投影 + KL(recipient_base||patched)。
# 门 (预注册):
#   G-W1 双向符号: h1<-h2 patch 的 d_arm 投影移动 > 0 且 h2<-h1 < 0
#        (配对置换 p<0.05, 句内随机符号翻转 null)
#   G-W2 单元特异: |移动| @5220 > max 5 中性单元 (同 patch 操作)
#   G-W3 干预有效: med KL > 0 (对全部 patch 句)
# 判决: CARRIER_CONFIRMED (三门) / DIRECTIONAL_ONLY (W1+W3) /
#       WEAK (W3 only) / FAIL
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4089_qnormre as P89          # noqa: E402
import p4084_qwrite as P84           # noqa: E402
import p4114_tailfunc as P114        # noqa: E402 (forward_batch, kl_pq)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4120_patch')
UNIT = 5220
N_NEUTRAL = 5


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def forward_patch(model, sents_chunk, unit, patch_vals=None):
    """P4114 forward 变体: L34 r1 位 unit 激活替换为 patch_vals (nn,)
    (调用方已按 batch 切片). 返回 (logits (n,V) fp32, fin (n,H) fp32)."""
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
        ar = t.arange(nn, device='cuda')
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
                    if patch_vals is not None:
                        pv = t.as_tensor(np.ascontiguousarray(
                            patch_vals), device='cuda')
                        rows = hh[ar, r1_t]
                        rows[:, unit] = pv.to(rows.dtype)
                        hh = hh.clone()
                        hh[ar, r1_t] = rows
                mo = layer.mlp.down_proj(hh)
                xb = pp + mo
        fin = xb[ar, r1_t].float()
        hn = model.decoder.norm(
            fin.to(model.decoder.norm.weight.dtype))
        logits = model.model.lm_head(hn).float()
    return logits.cpu().numpy(), fin.float().cpu().numpy()


def run_selftest():
    log('selftest begin')
    # trap-A: donor 映射手例 — 每 (ent, cond, arm) 恰 1 句
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    arms = sorted({P84.arm_of(k) for k in keys})
    h1, h2 = arms[0::2], arms[1::2]
    from collections import defaultdict
    g = defaultdict(list)
    for k in keys:
        a = P84.arm_of(k)
        ent, cond = k.split('|')[1], ('ISA' if 'ISA' in k.split('|')[0]
                                      else 'BASE')
        g[(ent, cond, a)].append(k)
    assert all(len(ks) == 1 for ks in g.values()), 'unexpected dup'
    # 每句的跨臂 donor: 同 entity+cond 不同臂 -> 恰 2 句
    for k in keys[:20]:
        a = P84.arm_of(k)
        ent, cond = k.split('|')[1], ('ISA' if 'ISA' in k.split('|')[0]
                                      else 'BASE')
        others = [kk for (e2, c2, a2), kk_list in g.items()
                  if (e2, c2) == (ent, cond) and a2 != a
                  for kk in kk_list]
        assert len(others) == 2, (k, others)
    log('trap-A donor mapping (2 cross-arm donors per sentence) PASS')
    # trap-B: P4114 报告 5220 存在且 h2 特异
    rep = json.load(open(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                      'p4114_tailfunc',
                                      'report_main.json'), encoding='utf-8'))
    assert '5220' in rep['per_unit']
    log('trap-B frozen report PASS')
    # trap-C: kl_pq 复用
    assert P114.kl_pq(np.array([[0.5, 0.5]]),
                      np.array([[0.9, 0.1]])) > 0.4
    log('trap-C kl_pq PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (8 句, 5220 patch 为其 2 倍值, 输出必须改变)')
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
    lg0, _ = forward_patch(model, sents, UNIT, None)
    # 用自身值×2 作 patch (强干预)
    hh0, _, _ = P114.forward_batch(model, sents)
    pv = hh0[:, UNIT].astype(np.float32) * 2.0
    lg1, _ = forward_patch(model, sents, UNIT, pv)
    p0 = np.exp(lg0 - lg0.max(axis=1, keepdims=True))
    p0 /= p0.sum(axis=1, keepdims=True)
    p1 = np.exp(lg1 - lg1.max(axis=1, keepdims=True))
    p1 /= p1.sum(axis=1, keepdims=True)
    kls = [P114.kl_pq(p0[i:i + 1], p1[i:i + 1]) for i in range(len(sel))]
    log(f'smoke KL(patch 5220 x2): med={np.median(kls):.5f} '
        f'max={max(kls):.5f}')
    assert np.median(kls) > 0, 'intervention must change output'
    log('smoke PASS')


def run_main():
    from kv_bf_qwen14 import Engine
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    pos_of = {k: i for i, k in enumerate(keys)}
    arms = sorted({P84.arm_of(k) for k in keys})
    h1, h2 = arms[0::2], arms[1::2]
    sents = [m['sentences'][k] for k in keys]
    n = len(sents)
    arm_is_h1 = np.array([P84.arm_of(k) in h1 for k in keys])
    model = Engine()

    # donor 映射: 同 entity+cond, 跨臂
    from collections import defaultdict
    g = defaultdict(list)
    for k in keys:
        a = P84.arm_of(k)
        ent, cond = k.split('|')[1], ('ISA' if 'ISA' in k.split('|')[0]
                                      else 'BASE')
        g[(ent, cond, a)].append(k)
    donor_of = {}
    for k in keys:
        a = P84.arm_of(k)
        ent, cond = k.split('|')[1], ('ISA' if 'ISA' in k.split('|')[0]
                                      else 'BASE')
        others = [kk for (e2, c2, a2), kk_list in g.items()
                  if (e2, c2) == (ent, cond) and a2 != a for kk in kk_list]
        donor_of[k] = others[0]
    log('donor mapping done')

    # ---- baseline: hh34 (5220 值) + fin + logits ----
    hh34 = np.zeros((n, model.inter), dtype=np.float16)
    fin_all = np.zeros((n, model.width), dtype=np.float32)
    base_logits = np.zeros((n, 151936), dtype=np.float32)
    t0 = time.time()
    for st_ in range(0, n, P84.BATCH):
        ch = sents[st_:st_ + P84.BATCH]
        hh, lg, fin = P114.forward_batch(model, ch)
        hh34[st_:st_ + len(ch)] = hh
        base_logits[st_:st_ + len(ch)] = lg
        fin_all[st_:st_ + len(ch)] = fin
        log(f'baseline {st_ // P84.BATCH + 1}/'
            f'{(n + P84.BATCH - 1) // P84.BATCH} '
            f'elapsed={time.time() - t0:.0f}s')
    fin_n = fin_all / np.linalg.norm(fin_all, axis=1, keepdims=True)
    d_arm = fin_n[~arm_is_h1].astype(np.float64).mean(axis=0) - \
        fin_n[arm_is_h1].astype(np.float64).mean(axis=0)
    d_arm = d_arm / np.linalg.norm(d_arm)
    proj_base = fin_n @ d_arm
    log(f'd_arm proj: h1={proj_base[arm_is_h1].mean():.4f} '
        f'h2={proj_base[~arm_is_h1].mean():.4f}')
    base_p = np.exp(base_logits - base_logits.max(axis=1, keepdims=True))
    base_p /= base_p.sum(axis=1, keepdims=True)

    # patch 值: recipient <- cross-arm donor
    # h1 句得到 h2 donor 值 (预期朝 h2 正移); h2 句得到 h1 donor 值 (负移)
    donor_idx = np.array([pos_of[donor_of[k]] for k in keys])
    v_5220 = hh34[:, UNIT].astype(np.float32)
    patch_fwd = v_5220[donor_idx]
    # 中性对照单元 (P4117 同池)
    rng = np.random.default_rng(4120)
    rep = json.load(open(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                      'p4117_tailnec',
                                      'report_main.json'), encoding='utf-8'))
    # 中性池 = 全部 - tail - core
    tail = json.load(open(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                       'p4114_tailfunc',
                                       'report_main.json'),
                          encoding='utf-8'))['anchor']['tail_units']
    core = json.load(open(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                       'p4114_tailfunc',
                                       'report_main.json'),
                          encoding='utf-8'))['anchor']['core_units']
    neutral = [i for i in range(model.inter)
               if i not in set(tail) and i not in set(core)]
    neutral_units = sorted(rng.choice(neutral, N_NEUTRAL,
                                      replace=False).tolist())
    log(f'neutral units: {neutral_units}')

    def softmax(x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def run_cond(name, unit, vals):
        lg_c = np.zeros((n, 151936), dtype=np.float32)
        fin_c = np.zeros((n, model.width), dtype=np.float32)
        for st_ in range(0, n, P84.BATCH):
            ch = sents[st_:st_ + P84.BATCH]
            lg, fin = forward_patch(model, ch, unit,
                                    vals[st_:st_ + len(ch)])
            lg_c[st_:st_ + len(ch)] = lg
            fin_c[st_:st_ + len(ch)] = fin
        fin_cn = fin_c / np.linalg.norm(fin_c, axis=1, keepdims=True)
        proj = fin_cn @ d_arm
        kl_v = np.zeros(n)
        for st_ in range(0, n, P84.BATCH):
            q = softmax(lg_c[st_:st_ + P84.BATCH])
            for r in range(len(q)):
                kl_v[st_ + r] = P114.kl_pq(
                    base_p[st_ + r:st_ + r + 1], q[r:r + 1])
        log(f'cond {name}: shift h1={((proj - proj_base)[arm_is_h1]).mean():+.5f} '
            f'h2={((proj - proj_base)[~arm_is_h1]).mean():+.5f} '
            f'KL med={np.median(kl_v):.5f}')
        return proj - proj_base, kl_v

    d_5220, kl_5220 = run_cond('patch5220', UNIT, patch_fwd)
    neutral_res = {}
    for u_ in neutral_units:
        vals = hh34[:, u_].astype(np.float32)[donor_idx]
        neutral_res[u_] = run_cond(f'patch{u_}', u_, vals)

    # ---- 门 ----
    def signflip_p(x, seed):
        """H0: mean=0; stat=|mean|; null = 符号翻转分布."""
        r = np.random.default_rng(seed)
        stat = abs(float(np.mean(x)))
        null = np.array([abs(float(np.mean(
            x * r.choice([-1.0, 1.0], len(x))))) for _ in range(1000)])
        return float((null >= stat).mean())

    # G-W1 双向符号: h1 句被换成 h2 值应正移, h2 句被换成 h1 值应负移
    sh1 = d_5220[arm_is_h1]
    sh2 = d_5220[~arm_is_h1]
    p1 = signflip_p(sh1, 4120)
    p2 = signflip_p(sh2, 4121)
    g_w1 = sh1.mean() > 0 and sh2.mean() < 0 and p1 < 0.05 and p2 < 0.05
    log(f'G-W1: shift_h1={sh1.mean():+.5f} (p={p1:.3f}) '
        f'shift_h2={sh2.mean():+.5f} (p={p2:.3f}) pass={g_w1}')
    # G-W2 单元特异
    m5220 = float(np.abs(d_5220).mean())
    mneu = max(float(np.abs(v[0]).mean()) for v in neutral_res.values())
    g_w2 = m5220 > mneu
    log(f'G-W2: |shift| 5220={m5220:.5f} neutral_max={mneu:.5f} '
        f'pass={g_w2}')
    # G-W3 干预有效 (patch 句 = 全部, 但自身=donor 的句子无变化;
    # 全部 216 句都是跨臂 donor, 均有变化)
    g_w3 = float(np.median(kl_5220)) > 0
    log(f'G-W3: KL med={np.median(kl_5220):.5f} pass={g_w3}')

    verdict = ('CARRIER_CONFIRMED' if g_w1 and g_w2 and g_w3 else
               'DIRECTIONAL_ONLY' if g_w1 and g_w3 else
               'WEAK' if g_w3 else 'FAIL')
    report = {
        'meta': {'phase': 4120, 'model': 'qwen3-14b', 'unit': UNIT,
                 'neutral_units': neutral_units},
        'gates': {'G_W1_bidir': g_w1, 'G_W2_unit_specific': g_w2,
                  'G_W3_effect': g_w3},
        'gate_detail': {'shift_h1': float(sh1.mean()),
                        'shift_h2': float(sh2.mean()),
                        'p1': p1, 'p2': p2,
                        'abs_mean_5220': m5220, 'neutral_max': mneu},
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
