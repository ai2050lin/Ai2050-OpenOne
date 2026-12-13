# P4104 gemma gap 逐句符号分层去投影 (P4097 G-C2 反常的机制分解)
# 假设: P4097 去投影 med 上升 (+3.89) 由「投影为负的多数句」主导——
# 在这些句上去除负分量=加正向量。分层检验:
#   正投影子群去投影 -> disc 应降 (必要性证据)
#   负投影子群去投影 -> disc 应升 (反常解释验证)
# null: 各子群内随机方向同幅度去投影 (x4 seeds each)
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4065_driftsem as P65          # noqa: E402  (p4020 材料)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4104_symband')
N_LAYERS = 34
BATCH = 24
INJ_LAYERS = [31, 32, 33]
READ_L = N_LAYERS - 1
N_NULL = 4
RNG_SEED = 4104


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_materials():
    D = P65.load_inputs()
    keys = D['keys']
    sents = [D['m']['sentences'][k] for k in keys]
    classes = D['classes']
    ce = D['ce']
    e2c = D['e2c']
    cls_rows = {}
    for c in classes:
        isa, base = [], []
        for i, k in enumerate(keys):
            e = k.split('|')[1]
            if e2c[e] != c:
                continue
            (isa if 'ISA' in k else base).append(i)
        cls_rows[c] = (np.array(isa, dtype=int),
                       np.array(base, dtype=int))
    cond = np.array([1 if 'ISA' in k else 0 for k in keys])
    cls_of = np.array([classes.index(e2c[k.split('|')[1]])
                       for k in keys])
    return D, keys, sents, classes, ce, e2c, cls_rows, cond, cls_of


def class_diff_rows(V, cls_rows, classes):
    """ISA-BASE 组均值差 (P4093 口径)."""
    vc = np.zeros((len(classes), V.shape[1]))
    for ci, c in enumerate(classes):
        isa, base = cls_rows[c]
        vc[ci] = V[isa].mean(axis=0) - V[base].mean(axis=0)
    return vc


def run_forward(model, t, sents, ops, cls_of, capture_layers):
    """sandwich 前向; ops: {layer: (mode, mask_fn, dirs_fn)}.
    mask_fn(cls_chunk)->bool ndarray; dirs_fn(cls_chunk)->tensor."""
    n = len(sents)
    pad = model.tok.pad_token_id
    from p3962_d2_qwen14_cross import build_batch
    out_states = {L: np.zeros((n, model.decoder.embed_tokens.weight.
                              shape[1]), dtype=np.float32)
                  for L in capture_layers}
    with t.no_grad():
        for st_ in range(0, n, BATCH):
            chunk = sents[st_:st_ + BATCH]
            nn = len(chunk)
            cls_chunk = cls_of[st_:st_ + nn]
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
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
                if b in ops:
                    mode, mask_fn, dirs_fn = ops[b]
                    m_ = mask_fn(cls_chunk)
                    if m_.any():
                        rows = out[range(nn), r1]
                        dirs = dirs_fn(cls_chunk)
                        sel = t.tensor(np.where(m_)[0], device='cuda')
                        rows_sel = rows[sel]
                        if mode == 'projout':
                            coef = (rows_sel * dirs[sel]).sum(
                                -1, keepdim=True) / \
                                (dirs[sel] * dirs[sel]).sum(
                                    -1, keepdim=True).clamp(min=1e-12)
                            rows_sel = rows_sel - coef * dirs[sel]
                        rows = rows.clone()
                        rows[sel] = rows_sel.to(rows.dtype)
                        out[range(nn), r1] = rows.to(out.dtype)
                if b in capture_layers:
                    out_states[b][st_:st_ + nn] = out[range(nn), r1].float(
                    ).cpu().numpy()
                xb = out
    return out_states


def run_selftest():
    log('selftest begin')
    import torch
    t = torch
    # trap-A: 分层投影机器 (合成重尾)
    rng = np.random.default_rng(RNG_SEED)
    proj = np.concatenate([np.full(80, -1.0), [20.0] * 20])
    assert (proj > 0).sum() == 20 and np.median(proj) < 0
    # trap-B: 子群掩码投影 (合成张量)
    x = torch.randn(6, 4, dtype=torch.float64)
    v = torch.randn(6, 4, dtype=torch.float64)
    sel = t.tensor([1, 3, 5])
    coef = (x[sel] * v[sel]).sum(-1, keepdim=True) / \
        (v[sel] * v[sel]).sum(-1, keepdim=True).clamp(min=1e-12)
    xs = x.clone()
    xs[sel] = x[sel] - coef * v[sel]
    assert torch.allclose((xs[sel] * v[sel]).sum(-1),
                          torch.zeros(3, dtype=torch.float64),
                          atol=1e-10), 'trap-B subgroup projout'
    assert torch.allclose(xs[[0, 2, 4]], x[[0, 2, 4]]), 'trap-B others'
    # trap-C: 材料
    D, keys, sents, classes, ce, e2c, cls_rows, cond, cls_of = \
        load_materials()
    assert len(sents) == 216 and set(np.unique(cond)) == {0, 1}
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (8 sentences structural)')
    D, keys, sents, classes, ce, e2c, cls_rows, cond, cls_of = \
        load_materials()
    import torch
    from kv_bf_gemma3 import Engine
    model = Engine()
    t = torch
    d = model.decoder.embed_tokens.weight.shape[1]
    rng = np.random.default_rng(RNG_SEED)
    dlt = rng.standard_normal((len(classes), d)).astype(np.float32)
    dlt_t = torch.tensor(dlt, device='cuda')
    mask_pos = lambda cl: np.array([i % 2 == 0 for i in range(len(cl))])
    dirs_fn = lambda cl: dlt_t[cl]
    st = run_forward(model, t, sents[:8],
                     {L: ('projout', mask_pos, dirs_fn)
                      for L in INJ_LAYERS}, cls_of[:8],
                     capture_layers=[READ_L])
    assert np.isfinite(st[READ_L]).all()
    model.close()
    log('smoke PASS')


def run_main():
    log('main begin (gemma-3-4b-it, 216 sentences, symbol-band arms)')
    D, keys, sents, classes, ce, e2c, cls_rows, cond, cls_of = \
        load_materials()
    n = len(sents)
    import torch
    from kv_bf_gemma3 import Engine
    model = Engine()
    t = torch
    d = model.decoder.embed_tokens.weight.shape[1]
    rng = np.random.default_rng(RNG_SEED)
    CAP = sorted(set(INJ_LAYERS) | {READ_L})

    # ---- A0 基线 + delta + 子群划分 ----
    log('arm A0 baseline')
    st0 = run_forward(model, t, sents, {}, cls_of, capture_layers=CAP)
    delta = {L: class_diff_rows(st0[L].astype(np.float64), cls_rows,
                                classes) for L in INJ_LAYERS}
    delta34 = class_diff_rows(st0[READ_L].astype(np.float64),
                              cls_rows, classes)
    disc_mu, disc_sd = [], []
    for ci, c in enumerate(classes):
        _, base = cls_rows[c]
        proj = st0[READ_L][base].astype(np.float64) @ delta34[ci]
        disc_mu.append(proj.mean())
        disc_sd.append(proj.std() + 1e-12)

    def disc_of(states_L):
        h = states_L.astype(np.float64)
        out = np.zeros(n)
        for ci in range(len(classes)):
            m = cls_of == ci
            out[m] = (h[m] @ delta34[ci] - disc_mu[ci]) / disc_sd[ci]
        return out

    disc0 = disc_of(st0[READ_L])
    # ISA 句符号分层 (按带内平均投影符号)
    isa_rows = np.where(cond == 1)[0]
    band_proj = np.zeros(n)
    for L in INJ_LAYERS:
        V = st0[L].astype(np.float64)
        p = np.zeros(n)
        for ci in range(len(classes)):
            m = cls_of == ci
            dd = delta[L][ci]
            p[m] = V[m] @ dd / (np.linalg.norm(dd) + 1e-12)
        band_proj += p
    band_proj /= len(INJ_LAYERS)
    pos_mask = np.zeros(n, dtype=bool)
    pos_mask[isa_rows] = band_proj[isa_rows] > 0
    neg_mask = np.zeros(n, dtype=bool)
    neg_mask[isa_rows] = band_proj[isa_rows] <= 0
    log(f'symbol split: ISA pos={int(pos_mask.sum())} '
        f'neg={int(neg_mask.sum())} (of {len(isa_rows)})')

    dirs_t = {L: torch.tensor(delta[L].astype(np.float32), device='cuda')
              for L in INJ_LAYERS}
    null_dirs = {}
    for L in INJ_LAYERS:
        norms = np.linalg.norm(delta[L], axis=1)
        nd = rng.standard_normal((N_NULL, len(classes), d)).astype(
            np.float32)
        nd /= np.linalg.norm(nd, axis=2, keepdims=True)
        nd *= norms[None, :, None]
        null_dirs[L] = torch.tensor(nd, device='cuda')

    def run_arm_fixed(group_mask, null_i=None):
        ops = {}
        for L in INJ_LAYERS:
            dt = dirs_t[L] if null_i is None else null_dirs[L][null_i]
            ops[L] = ('projout', group_mask,
                      (lambda cl, d_=dt: d_[cl]))
        return run_forward_masked(model, t, sents, ops, cls_of,
                                  capture_layers=[READ_L])[READ_L]

    results = {}
    results['pos'] = run_arm_fixed(pos_mask)
    results['neg'] = run_arm_fixed(neg_mask)
    log('arms projout-pos / projout-neg done')
    null_pos, null_neg = [], []
    for i in range(N_NULL):
        rp = run_arm_fixed(pos_mask, null_i=i)
        dsc = disc_of(rp)
        null_pos.append(float(np.median(
            dsc[pos_mask] - disc0[pos_mask])))
        rn = run_arm_fixed(neg_mask, null_i=i)
        dsc = disc_of(rn)
        null_neg.append(float(np.median(
            dsc[neg_mask] - disc0[neg_mask])))
        log(f'null {i}: pos med Δ={null_pos[-1]:.3f} '
            f'neg med Δ={null_neg[-1]:.3f}')
    dsc_p = disc_of(results['pos'])
    dsc_n = disc_of(results['neg'])
    d_pos = float(np.median(dsc_p[pos_mask] - disc0[pos_mask]))
    d_neg = float(np.median(dsc_n[neg_mask] - disc0[neg_mask]))
    log(f'projout-pos Δdisc med={d_pos:.3f} '
        f'(null med={np.median(null_pos):.3f} min={min(null_pos):.3f})')
    log(f'projout-neg Δdisc med={d_neg:.3f} '
        f'(null med={np.median(null_neg):.3f} max={max(null_neg):.3f})')
    g_d1 = d_pos < 0 and d_pos < min(null_pos)
    g_d2 = d_neg > 0 and d_neg > max(null_neg)
    log(f'G-D1 pos-group necessity={g_d1} G-D2 neg-group '
        f'explanation={g_d2}')
    verdict = ('NECESSITY_CONFIRMED' if (g_d1 and g_d2)
               else 'POS_ONLY' if g_d1
               else 'NO_SUBGROUP_EFFECT')
    report = {'meta': {'phase': 4104, 'model': 'gemma-3-4b-it',
                       'n': n, 'inj_layers': INJ_LAYERS,
                       'n_null': N_NULL},
              'split': {'isa_pos': int(pos_mask.sum()),
                        'isa_neg': int(neg_mask.sum())},
              'results': {'d_pos': d_pos, 'd_neg': d_neg,
                          'null_pos': null_pos, 'null_neg': null_neg},
              'gates': {'G_D1_pos_necessity': g_d1,
                        'G_D2_neg_explanation': g_d2},
              'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT: {verdict}')
    model.close()


def run_forward_masked(model, t, sents, ops, cls_of, capture_layers):
    """run_forward 变体: ops {layer: (mode, global_mask, dirs_fn)};
    global_mask 是长度 n 的 bool 数组, packet 内切片."""
    n = len(sents)
    pad = model.tok.pad_token_id
    from p3962_d2_qwen14_cross import build_batch
    out_states = {L: np.zeros((n, model.decoder.embed_tokens.weight.
                              shape[1]), dtype=np.float32)
                  for L in capture_layers}
    with t.no_grad():
        for st_ in range(0, n, BATCH):
            chunk = sents[st_:st_ + BATCH]
            nn = len(chunk)
            cls_chunk = cls_of[st_:st_ + nn]
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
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
                if b in ops:
                    mode, gmask, dirs_fn = ops[b]
                    m_ = gmask[st_:st_ + nn]
                    if m_.any():
                        sel = np.where(m_)[0]
                        rows = out[range(nn), r1]
                        dirs = dirs_fn(cls_chunk)
                        sel_t = t.tensor(sel, device='cuda')
                        rs = rows[sel_t]
                        coef = (rs * dirs[sel_t]).sum(-1, keepdim=True) \
                            / (dirs[sel_t] * dirs[sel_t]).sum(
                                -1, keepdim=True).clamp(min=1e-12)
                        rs = rs - coef * dirs[sel_t]
                        rows = rows.clone()
                        rows[sel_t] = rs.to(rows.dtype)
                        out[range(nn), r1] = rows.to(out.dtype)
                if b in capture_layers:
                    out_states[b][st_:st_ + nn] = out[range(nn), r1].float(
                    ).cpu().numpy()
                xb = out
    return out_states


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
