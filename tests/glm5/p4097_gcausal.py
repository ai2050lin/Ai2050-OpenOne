# P4097 gemma 末段私有 gap 因果检验 (P4093 G-K1 末段 L30-33 显著的因果回查)
# 注入充分性: BASE 句加 α·δ̂_c → L33 判别分应升 (null: 随机方向同范数)
# 必要性: ISA 句去 δ̂_c 投影 → 判别分应降 (null: 去随机方向投影)
# 剂量: α=0.5/1/2 单调
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4065_driftsem as P65          # noqa: E402  (p4020 材料)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4097_gcausal')
N_LAYERS = 34
BATCH = 24
INJ_LAYERS = [31, 32, 33]
READ_L = N_LAYERS - 1        # gemma-3-4b 索引 0..33, 读出=L33
ALPHAS = [0.5, 1.0, 2.0]
N_NULL = 8
RNG_SEED = 4097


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
    cls_rows = {}
    for c in classes:
        isa, base = [], []
        for i, k in enumerate(keys):
            e = k.split('|')[1]
            if e2c[e] != c:
                continue
            (isa if 'ISA' in k else base).append(i)
        assert len(isa) >= 2 and len(base) >= 2, f'class {c} rows'
        cls_rows[c] = (np.array(isa, dtype=int),
                       np.array(base, dtype=int))
    cond = np.array([1 if 'ISA' in k else 0 for k in keys])
    cls_of = np.array([classes.index(e2c[k.split('|')[1]])
                       for k in keys])
    return D, keys, sents, ents, classes, ce, e2c, cls_rows, cond, cls_of


def class_diff_rows(V, cls_rows, classes):
    """ISA-BASE 组均值差 (P4093 class_diff 同口径; 其 docstring
    '类内中心化'为误导, 实现为原始差). 返回 vc (n_classes, d)."""
    vc = np.zeros((len(classes), V.shape[1]))
    for ci, c in enumerate(classes):
        isa, base = cls_rows[c]
        vc[ci] = V[isa].mean(axis=0) - V[base].mean(axis=0)
    return vc


def run_forward(model, t, sents, ops, cls_of, capture_layers):
    """sandwich 前向. ops: {layer: (mode, dirs_fn)}.
    dirs_fn(cls_chunk_np) -> torch (nn, d) 行级方向 (按句类).
    mode 'inj': out[r1]+=dirs; 'projout': 去 out[r1] 在 dirs 上投影.
    返回 {layer: (n,d) fp32 states}."""
    n = len(sents)
    pad = model.tok.pad_token_id
    from p3962_d2_qwen14_cross import build_batch
    out_states = {L: np.zeros((n, model.decoder.embed_tokens.weight.
                              shape[1]), dtype=np.float32)
                  for L in capture_layers}
    done = 0
    t0 = time.time()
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
                    mode, dirs_fn = ops[b]
                    dirs = dirs_fn(cls_chunk)
                    rows = out[range(nn), r1]
                    if mode == 'inj':
                        rows = rows + dirs
                    else:                                  # projout
                        coef = (rows * dirs).sum(-1, keepdim=True) / \
                            (dirs * dirs).sum(-1, keepdim=True
                                              ).clamp(min=1e-12)
                        rows = rows - coef * dirs
                    out[range(nn), r1] = rows.to(out.dtype)
                if b in capture_layers:
                    out_states[b][st_:st_ + nn] = out[range(nn), r1].float(
                    ).cpu().numpy()
                xb = out
            done += nn
            log(f'  packet {st_ // BATCH + 1}/{(n + BATCH - 1) // BATCH} '
                f'done={done}/{n} elapsed={time.time() - t0:.0f}s')
    return out_states


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(RNG_SEED)
    import torch
    t = torch
    # trap-A: projout 恒等 (去自身投影后与方向正交; 移除量=coef*norm)
    d = 16
    x = torch.randn(4, d, dtype=torch.float64)
    v = torch.randn(d, dtype=torch.float64).repeat(4, 1)
    coef = (x * v).sum(-1, keepdim=True) / (v * v).sum(-1, keepdim=True)
    xp = x - coef * v
    assert torch.allclose((xp * v).sum(-1),
                          torch.zeros(4, dtype=torch.float64),
                          atol=1e-10), 'trap-A projout orth'
    assert torch.allclose((x - xp).norm(dim=1),
                          coef.squeeze(1).abs() * v[0].norm(),
                          atol=1e-8), 'trap-A removed norm'
    # trap-B: disc 剂量单调 (合成线性投影)
    delta = rng.standard_normal(16)
    vals = [float(a * delta @ delta) for a in (0.5, 1.0, 2.0)]
    assert vals[0] < vals[1] < vals[2], 'trap-B dose monotonic'
    # trap-C: 材料类行完整 (ISA/BASE 对齐)
    D, keys, sents, ents, classes, ce, e2c, cls_rows, cond, cls_of = \
        load_materials()
    assert len(sents) == 216
    assert set(np.unique(cond)) == {0, 1}
    for c in classes:
        isa, base = cls_rows[c]
        assert (cond[isa] == 1).all() and (cond[base] == 0).all()
    # trap-D: class_diff_rows 非零且方向正确 (合成: ISA 组偏移 +delta)
    d_ = 8
    V = rng.standard_normal((12, d_))
    rows = {'X': (np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])),
            'Y': (np.array([8, 9]), np.array([10, 11]))}
    V[rows['X'][0]] += 3.0
    vc = class_diff_rows(V, rows, ['X', 'Y'])
    assert np.linalg.norm(vc[0]) > 2.0, 'trap-D delta nonzero'
    proj_x = V[rows['X'][0]].mean(axis=0) @ vc[0] - \
        V[rows['X'][1]].mean(axis=0) @ vc[0]
    assert proj_x > 0, 'trap-D delta direction'
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (8 sentences, arm structure)')
    D, keys, sents, ents, classes, ce, e2c, cls_rows, cond, cls_of = \
        load_materials()
    import torch
    from kv_bf_gemma3 import Engine
    model = Engine()
    t = torch
    d = model.decoder.embed_tokens.weight.shape[1]
    rng = np.random.default_rng(RNG_SEED)
    dlt = rng.standard_normal((len(classes), d)).astype(np.float32)
    dlt_t = torch.tensor(dlt, device='cuda')

    def dirs_fn(cls_chunk):
        return dlt_t[cls_chunk]

    st1 = run_forward(model, t, sents[:8],
                      {L: ('inj', dirs_fn) for L in INJ_LAYERS},
                      cls_of[:8], capture_layers=[READ_L])
    assert np.isfinite(st1[READ_L]).all()
    st2 = run_forward(model, t, sents[:8],
                      {L: ('projout', dirs_fn) for L in INJ_LAYERS},
                      cls_of[:8], capture_layers=[READ_L])
    assert np.isfinite(st2[READ_L]).all()
    model.close()
    log('smoke PASS')


def run_main():
    log('main begin (gemma-3-4b-it, 216 sentences, causal arms)')
    D, keys, sents, ents, classes, ce, e2c, cls_rows, cond, cls_of = \
        load_materials()
    n = len(sents)
    assert n == 216
    import torch
    from kv_bf_gemma3 import Engine
    model = Engine()
    t = torch
    d = model.decoder.embed_tokens.weight.shape[1]
    rng = np.random.default_rng(RNG_SEED)
    CAP = sorted(set(INJ_LAYERS) | {READ_L})

    # ---- A0 基线 + delta 估计 ----
    log('arm A0 baseline')
    st0 = run_forward(model, t, sents, {}, cls_of, capture_layers=CAP)
    delta = {}
    for L in INJ_LAYERS:
        delta[L] = class_diff_rows(st0[L].astype(np.float64),
                                   cls_rows, classes)
    delta34 = class_diff_rows(st0[READ_L].astype(np.float64),
                              cls_rows, classes)
    disc_base_mu, disc_base_sd = [], []
    for ci, c in enumerate(classes):
        _, base = cls_rows[c]
        proj = st0[READ_L][base].astype(np.float64) @ delta34[ci]
        disc_base_mu.append(proj.mean())
        disc_base_sd.append(proj.std() + 1e-12)

    def disc_of(states_L):
        h = states_L.astype(np.float64)
        out = np.zeros(n)
        for ci in range(len(classes)):
            m = cls_of == ci
            p = h[m] @ delta34[ci]
            out[m] = (p - disc_base_mu[ci]) / disc_base_sd[ci]
        return out

    disc0 = disc_of(st0[READ_L])
    log(f'A0 disc med ISA={np.median(disc0[cond == 1]):.3f} '
        f'BASE={np.median(disc0[cond == 0]):.3f}')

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

    def arm(tag, mode, alpha=None, null_i=None):
        ops = {}
        for L in INJ_LAYERS:
            dt = dirs_t[L] if null_i is None else null_dirs[L][null_i]
            if mode == 'inj':
                def dirs_fn(cl, d_=dt, a=alpha):
                    return d_[cl] * a
                ops[L] = ('inj', dirs_fn)
            else:
                def dirs_fn(cl, d_=dt):
                    return d_[cl]
                ops[L] = ('projout', dirs_fn)
        st = run_forward(model, t, sents, ops, cls_of,
                         capture_layers=[READ_L])
        return st[READ_L]

    # ---- 注入臂 (BASE 句; ISA 句不加) ----
    dd = {}
    for a_ in ALPHAS:
        st = arm(f'inj{a_}', 'inj', alpha=a_)
        # 注入只作用于 BASE 行: 通过掩码混合
        dsc = disc_of(st)
        # 混合: BASE 行用干预态, ISA 行保持基线
        mixed = disc0.copy()
        mixed[cond == 0] = dsc[cond == 0]
        dd[f'inj{a_}'] = mixed
        log(f'arm inj{a_} dBASE med={np.median(dsc[cond == 0]):.3f} '
            f'delta={np.median(dsc[cond == 0] - disc0[cond == 0]):.3f}')
    # null 注入 (同 alpha=1)
    null_med = []
    for i in range(N_NULL):
        st = arm(f'ninj{i}', 'inj', alpha=1.0, null_i=i)
        dsc = disc_of(st)
        dm = dsc[cond == 0] - disc0[cond == 0]
        null_med.append(float(np.median(dm)))
        log(f'arm null-inj{i} dBASE med={np.median(dm):.3f}')
    null_med = np.array(null_med)

    # ---- 去投影臂 (ISA 句) ----
    st = arm('projout', 'projout')
    dsc = disc_of(st)
    dp_isa = dsc[cond == 1] - disc0[cond == 1]
    med_projout = float(np.median(dp_isa))
    log(f'arm projout dISA med={med_projout:.3f}')
    null_proj = []
    for i in range(N_NULL):
        st = arm(f'nproj{i}', 'projout', null_i=i)
        dsc = disc_of(st)
        null_proj.append(float(np.median(dsc[cond == 1] -
                                         disc0[cond == 1])))
        log(f'arm null-proj{i} dISA med={null_proj[-1]:.3f}')
    null_proj = np.array(null_proj)

    # ---- 门 ----
    def inj_med(a_):
        return float(np.median(dd[f'inj{a_}'][cond == 0] -
                               disc0[cond == 0]))
    med_dose = [inj_med(a_) for a_ in ALPHAS]
    g_c1 = med_dose[1] > 0 and med_dose[1] > float(null_med.max())
    g_c2 = med_projout < 0 and med_projout < float(null_proj.min())
    g_c3 = med_dose[0] <= med_dose[1] <= med_dose[2]
    log(f'G-C1 inj1 med={med_dose[1]:.3f} null max={null_med.max():.3f} '
        f'pass={g_c1}')
    log(f'G-C2 projout med={med_projout:.3f} '
        f'null min={null_proj.min():.3f} pass={g_c2}')
    log(f'G-C3 dose {med_dose} monotonic={g_c3}')

    verdict = ('CAUSAL_CONFIRMED' if (g_c1 and g_c2 and g_c3)
               else 'INJ_ONLY' if g_c1
               else 'PROJ_ONLY' if g_c2
               else 'NO_CASUAL_ROLE')
    report = {'meta': {'phase': 4097, 'model': 'gemma-3-4b-it', 'n': n,
                       'inj_layers': INJ_LAYERS, 'n_null': N_NULL},
              'a0': {'disc_med_isa': float(np.median(disc0[cond == 1])),
                     'disc_med_base': float(np.median(disc0[cond == 0]))},
              'g_c1': {'med_inj1': med_dose[1], 'null_max':
                       float(null_med.max()), 'null_meds':
                       [round(x, 4) for x in null_med], 'pass': g_c1},
              'g_c2': {'med_projout': med_projout, 'null_min':
                       float(null_proj.min()), 'null_meds':
                       [round(x, 4) for x in null_proj], 'pass': g_c2},
              'g_c3': {'dose_meds': med_dose, 'pass': g_c3},
              'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT: {verdict}')
    model.close()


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
