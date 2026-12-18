# -*- coding: utf-8 -*-
"""P4415 SLOT_AXIS_INJECT — 槽轴因果注入（glm4-9b，L21 注入→L39 读出）。

PREREG: p4415_PREREG_v1.md (v1.1 注记: 轴=等级对比 level0−level1)。
把 P4413 冻结原始态重算的状态/部分/色主效应对比方向在中层 L21 注入，
穿 L21→L39 非线性计算后读 L39 槽投影：剂量单调 / 跨槽特异 / 双槽加性。
同义反复守卫: L21 注入→L39 读出保证全部效应为经验问题（L39 注入+
线性读出是构造恒等，禁用）。
"""
import os
import sys
import json
import time
import hashlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.abspath(os.path.join(HERE, '..', 'gpt5'))]

import p4245_hierarchy_compress as P45   # noqa: E402
import p4413_part_state_slots as P13     # noqa: E402

SEED = 4415
LAYERS = P13.LAYERS          # 40
L39 = LAYERS - 1             # 39
LINJ = 21                    # P4143 晚层级联带起点
CHUNK = 36
N_SENT = 36

ENTS_HO = ['葡萄', '柠檬', '梨', '菠萝', '芒果', '枣']   # 留出实体
PARTS = P13.PARTS         # 皮/瓤/核
COLORS_USE = ['红', '绿']   # v1.2: 36 句 = 6×3×2（PREREG v1.1 的 3 色与 36 句矛盾, 以预算 36 为准）
GAMMAS = [0.5, 1.0, 2.0]
SLOTS_INJ = ['s', 'p', 'c']

G_SPEC_RATIO = 5.0
G_ADD_TOL = 0.15
G_RND_FRAC = 0.10
GA0_TOL = 1e-6

RES = os.path.join(HERE, 'result', 'p4415_slot_axis_inject')
os.makedirs(RES, exist_ok=True)

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines():
    with open(os.path.join(RES, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines) + '\n')


def build_rows():
    rows = []
    for e in ENTS_HO:
        for p in PARTS:
            for c in COLORS_USE:
                rows.append(('carr', '', e, p, c,
                             f'{e}，{p}是{c}的。'))
    assert len(rows) == N_SENT
    return rows


def batch_prep_safe(model, seqs):
    """P4413 v1.1 同款：修复 P45.batch_prep 8 倍数 assert（P4319）。"""
    t = model.t
    encs = [model.tok.encode(s, add_special_tokens=False) for s in seqs]
    mx = max(len(x) for x in encs)
    width = ((mx + 8) // 8) * 8
    assert mx < width
    n = len(encs)
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long,
                 device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(encs):
        ids[i, -len(x):] = t.tensor(x, device='cuda')
        vb[i, -len(x):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask


def capture_l21_inject(model, sents, delta):
    """L39 末列态；delta (W,) numpy 或 None 注入 L21 输出末列残差流。
    out-of-place 加法（P4412 模式），仅末列。"""
    t = model.t
    n = len(sents)
    hid = model.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((n, hid), dtype=np.float32)
    dt = None
    if delta is not None:
        import torch as _t
        dt = _t.tensor(np.ascontiguousarray(
            delta.astype(np.float32)), dtype=_t.float32).cuda().reshape(1, 1, -1)
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = batch_prep_safe(model, seqs)
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(xb.shape[0], xb.shape[1], -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
                    if b == LINJ and dt is not None:
                        xb = xb.clone()
                        xb[:, -1:, :] = xb[:, -1:, :] + dt
        out[st:st + len(seqs)] = xb[:, -1, :].float().cpu().numpy()
    assert np.isfinite(out).all()
    return out


def ga0(model, rows):
    """装置确定性锚：同句重复采集两次逐位一致（P4412 G-A0 同款）。"""
    s1 = capture_l21_inject(model, [r[5] for r in rows[:8]], None)
    s2 = capture_l21_inject(model, [r[5] for r in rows[:8]], None)
    dev = float(np.abs(s1 - s2).max())
    log(f'G-A0 dev={dev}')
    return dev


# ------------------------------------------------------------------ axes
def recompute_axes():
    """从 P4413 冻结原始态重算 L39 主效应表 + 等级对比方向。
    返回 (axes, frac_main, frac_res, G-A0 结果)。"""
    z = np.load(os.path.join(P13.RES, 'states_glm.npz'))['states']
    H = z[:, :270, :].reshape(LAYERS, *P13.DIMS, -1)
    H39 = H[L39]
    m, mains, ints, res = P13.anova_layer(H39)
    tot = float(((H39 - m) ** 2).sum())
    NCELL = 270
    frac_main = {}
    for s in P13.SLOTS:
        em = float((mains[s] ** 2).sum()) * (NCELL / P13.DIMS[P13.SLOT_AX[s]])
        frac_main[s] = em / tot
    frac_res = float((res ** 2).sum()) / tot

    rep = json.load(open(os.path.join(
        P13.RES, 'report_main.json'), encoding='utf-8'))
    dev = max(abs(frac_main[s] - rep['frac_main'][s]) for s in P13.SLOTS)
    dev = max(dev, abs(frac_res - rep['frac_res']))
    ga0_ok = bool(dev <= GA0_TOL)
    log(f'axis recompute frac dev={dev:.3e} ok={ga0_ok}')

    axes = {}
    for s in SLOTS_INJ:
        d = mains[s][0] - mains[s][1]          # level0 − level1 对比
        nrm = float(np.linalg.norm(d))
        assert nrm > 0
        axes[s] = d / nrm
    return axes, frac_main, frac_res, ga0_ok


# ------------------------------------------------------------------ gates
def gate_dose(med_drho):
    """med_drho: {slot: {arm γ: median Δρ}} own-slot per γ。"""
    ok = []
    for s in SLOTS_INJ:
        v = med_drho[s]
        ok.append(v[2.0] > v[1.0] > v[0.5] > 0.0)
    n_pass = sum(ok)
    label = 'DOSE_PASS' if n_pass == len(SLOTS_INJ) else 'DOSE_FAIL'
    return label, n_pass, [bool(x) for x in ok]


def gate_spec(med_drho, cross):
    """γ=1 own Δρ 中位数 ≥ 5× 跨槽交叉响应中位数。
    cross: {(s,t): median Δρ_t under s-injection}（s 注入时 t 槽读出）。"""
    hits = []
    for s in SLOTS_INJ:
        own = med_drho[s][1.0]
        cross_m = max(abs(cross[(s, t)]) for t in SLOTS_INJ if t != s)
        hits.append(own >= G_SPEC_RATIO * cross_m)
    n = sum(hits)
    label = 'SPEC_HIT' if n == 3 else 'SPEC_PARTIAL' if n >= 1 else 'SPEC_MISS'
    return label, n, [bool(x) for x in hits]


def gate_add(med_add_ratio):
    label = 'ADDITIVE' if med_add_ratio < G_ADD_TOL else 'GEAR'
    return label, float(med_add_ratio)


def gate_rnd(med_rnd, min_own):
    label = 'RND_LOW' if med_rnd < G_RND_FRAC * min_own else 'RND_HIGH'
    return label, float(med_rnd), float(min_own)


def verdict_name(gd, gs, ga, gr):
    return f'SLOTINJ_{gd}_{gs}_{ga}_{gr}'


# ------------------------------------------------------------------ main
def main():
    import torch as _t
    t0 = time.time()
    rows = build_rows()
    import kv_bf_glm9
    m = kv_bf_glm9.Engine()

    # material roundtrip
    for *_, s in rows:
        enc = m.tok.encode(s, add_special_tokens=False)
        assert m.tok.decode(enc) == s, f'roundtrip fail: {s!r}'
    log('material OK')

    dev0 = ga0(m, rows)
    assert dev0 == 0.0, f'G-A0 device anchor fail {dev0}'

    axes, frac_main, frac_res, ga0_ok = recompute_axes()
    assert ga0_ok, 'G-A0 axis identity fail — abort (audit reshape)'
    sents = [r[5] for r in rows]

    rng = np.random.default_rng(SEED)
    rnd_vecs = []
    for s in SLOTS_INJ:
        nrm = float(np.linalg.norm(axes[s]))
        v = rng.normal(size=axes[s].shape[0])
        v /= np.linalg.norm(v)
        rnd_vecs.append(v * nrm)

    arm_specs = [('base', None)]
    for s in SLOTS_INJ:
        for g in GAMMAS:
            arm_specs.append((f'{s}@{g}', axes[s] * g))
    arm_specs.append(('joint_pc', axes['p'] + axes['c']))
    for i, v in enumerate(rnd_vecs):
        arm_specs.append((f'rnd{i}', v))
    assert len(arm_specs) == 14

    # ---- capture all arms
    states = {}
    for name, delta in arm_specs:
        states[name] = capture_l21_inject(m, sents, delta)
        log(f'arm {name} done ({time.time() - t0:.0f}s)')
    del m
    _t.cuda.empty_cache()

    # ---- 先落盘再判决
    np.savez_compressed(os.path.join(RES, 'arms_states.npz'),
                         **{k: v for k, v in states.items()})
    log(f'arms_states saved ({time.time() - t0:.0f}s)')

    # ---- readout
    A = {s: axes[s] for s in SLOTS_INJ}
    rho = {}
    for name, st in states.items():
        rho[name] = {s: st @ A[s] for s in SLOTS_INJ}
    base = rho['base']

    med_drho = {s: {} for s in SLOTS_INJ}
    for s in SLOTS_INJ:
        for g in GAMMAS:
            d = rho[f'{s}@{g}'][s] - base[s]
            med_drho[s][g] = float(np.median(d))
    cross_detail = {}
    cross = {}
    for s in SLOTS_INJ:
        for t2 in SLOTS_INJ:
            if t2 != s:
                d = rho[f'{s}@{1.0}'][t2] - base[t2]
                v = float(np.median(d))
                cross[(s, t2)] = v
                cross_detail[f'{s}->{t2}'] = v
    # per-sentence additivity ratio, then median (PREREG 逐字口径)
    dp_joint = (rho['joint_pc']['p'] - base['p']) \
        + (rho['joint_pc']['c'] - base['c'])
    dp_single = (rho['p@1.0']['p'] - base['p']) \
        + (rho['c@1.0']['c'] - base['c'])
    per_sent_ratio = np.abs(dp_joint - dp_single) / \
        (np.abs(dp_single) + 1e-12)
    med_add_ratio = float(np.median(per_sent_ratio))
    # per-sentence max over rnd arms & slots, then median (PREREG 逐字口径)
    rnd_stack = np.stack([np.abs(rho[f'rnd{i}'][s] - base[s])
                          for i in range(3) for s in SLOTS_INJ])
    med_rnd = float(np.median(rnd_stack.max(axis=0)))
    min_own = float(min(abs(med_drho[s][1.0]) for s in SLOTS_INJ))

    g_dose, n_dose, dose_ok = gate_dose(med_drho)
    g_spec, n_spec, spec_ok = gate_spec(med_drho, cross)
    g_add, add_ratio = gate_add(med_add_ratio)
    g_rnd, med_rnd_v, min_own_v = gate_rnd(med_rnd, min_own)
    verdict = verdict_name(g_dose, g_spec, g_add, g_rnd)
    log(f'VERDICT {verdict}')
    log(f'dose med={ {f"{s}@{g}": round(v, 3) for s in SLOTS_INJ for g, v in med_drho[s].items()} }')
    log(f'cross={ {k: round(v, 4) for k, v in cross_detail.items()} }')
    log(f'add_ratio={add_ratio:.4f} rnd={med_rnd_v:.4f} min_own={min_own_v:.3f}')

    rep = dict(
        verdict=verdict,
        gates=dict(
            G_DOSE=dict(label=g_dose, n_pass=n_dose,
                        per_slot=dose_ok, med=med_drho),
            G_SPEC=dict(label=g_spec, n_pass=n_spec, per_slot=spec_ok,
                        ratio=G_SPEC_RATIO, cross_detail=cross_detail),
            G_ADD=dict(label=g_add, ratio=add_ratio, tol=G_ADD_TOL),
            G_RND=dict(label=g_rnd, med=med_rnd_v, min_own=min_own_v,
                       frac=G_RND_FRAC),
        ),
        anchors=dict(ga0_dev=dev0, ga0_axis_ok=ga0_ok,
                     frac_main=frac_main, frac_res=frac_res,
                     prereg_sha='9168cbac6b7c224eea77e7c5bdacd9880eb822194edd5c22fb637a8b5c4155c(v1.0)+3cc26fbe(v1.1)',
                     states_sha='0faed5d409e3980d35127d03a61853b090a5aa8fd0a69c75653d2cb055c355de'),
        meta=dict(phase='p4415', seed=SEED, linj=LINJ, l39=L39,
                  gammas=GAMMAS, ents=ENTS_HO, parts=PARTS,
                  colors=COLORS_USE, n_sent=N_SENT,
                  arms=[a[0] for a in arm_specs],
                  elapsed_min=round((time.time() - t0) / 60, 1)),
    )
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    save_lines()
    log(f'elapsed={(time.time() - t0) / 60:.1f}min')
    return rep


# ------------------------------------------------------------------ selftest
def selftest():
    rng = np.random.default_rng(SEED)
    W = 24
    # st1: anova_layer on synthetic random structure — exact reconstruction
    # (constructive: pred = m + mains + ints, res≈0) + frozen energies
    n_s, n_e, n_p, n_c = 3, 2, 3, 2
    H = rng.normal(size=(n_s, n_e, n_p, n_c, W)).astype(np.float64)
    m, mains, ints, res = P13.anova_layer(H)
    pred = m.copy()
    for s in ['s', 'e', 'p', 'c']:
        sh = [1, 1, 1, 1, W]
        sh[P13.SLOT_AX[s]] = mains[s].shape[0]
        pred = pred + mains[s].reshape(sh)
    for (s, t), I in ints.items():
        sh = [1, 1, 1, 1, W]
        sh[P13.SLOT_AX[s]] = I.shape[0]
        sh[P13.SLOT_AX[t]] = I.shape[1]
        pred = pred + I.reshape(sh)
    assert np.abs((pred - H) - (-res)).max() == 0.0, \
        'anova reconstruction identity fail (res must equal H-pred)'
    # NOTE: anova_layer covers mains + pairwise ints only; 3-/4-way
    # interactions live in res — pred ≈ H is NOT expected on random data.
    tot, e_main, e_int, e_res = P13.energies(m, mains, ints, res, H)
    ssum = sum(e_main.values()) + sum(e_int.values()) + e_res
    assert abs(ssum - tot) / tot < 1e-9, 'conservation fail'
    log('st1 anova identity OK')

    # st2: contrast axis unit norm + determinism
    d = mains['s'][0] - mains['s'][1]
    assert np.linalg.norm(d) > 0
    u = d / np.linalg.norm(d)
    assert abs(np.linalg.norm(u) - 1) < 1e-12
    log('st2 contrast axis OK')

    # st3: gate logic
    med = {s: {0.5: 1.0, 1.0: 2.0, 2.0: 4.0} for s in SLOTS_INJ}
    lab, n, ok = gate_dose(med)
    assert lab == 'DOSE_PASS' and n == 3
    med2 = {s: {0.5: 4.0, 1.0: 2.0, 2.0: 1.0} for s in SLOTS_INJ}
    assert gate_dose(med2)[0] == 'DOSE_FAIL'
    # spec: own=10 all slots, cross=1 all pairs -> 10 >= 5×1 pass
    med3 = {s: {0.5: 5.0, 1.0: 10.0, 2.0: 20.0} for s in SLOTS_INJ}
    cross3 = {(s, t): 1.0 for s in SLOTS_INJ for t in SLOTS_INJ if t != s}
    lab, n, ok = gate_spec(med3, cross3)
    assert lab == 'SPEC_HIT' and n == 3, (lab, n)
    med4 = dict(med3)
    med4['p'] = {0.5: 0.1, 1.0: 0.2, 2.0: 0.3}   # own 0.2 < 5×cross(1.0)
    med4['c'] = {0.5: 0.15, 1.0: 0.3, 2.0: 0.6}  # own 0.3 < 5×cross(1.0)
    lab, n, ok = gate_spec(med4, cross3)
    assert lab == 'SPEC_PARTIAL' and n == 1, (lab, n)
    assert gate_add(0.10)[0] == 'ADDITIVE'
    assert gate_add(0.20)[0] == 'GEAR'
    assert gate_rnd(0.05, 2.0)[0] == 'RND_LOW'
    assert gate_rnd(0.3, 2.0)[0] == 'RND_HIGH'
    log('st3 gates OK')

    # st4: verdict naming all branches
    for gd in ('DOSE_PASS', 'DOSE_FAIL'):
        for gs in ('SPEC_HIT', 'SPEC_PARTIAL', 'SPEC_MISS'):
            for ga in ('ADDITIVE', 'GEAR'):
                for gr in ('RND_LOW', 'RND_HIGH'):
                    v = verdict_name(gd, gs, ga, gr)
                    assert v == f'SLOTINJ_{gd}_{gs}_{ga}_{gr}'
    log('st4 verdict naming OK')

    # st5: carrier rows shape + grid reshape order (P4413 state-major)
    rows = build_rows()
    assert len(rows) == N_SENT
    assert rows[0][2] == ENTS_HO[0] and rows[1][4] == COLORS_USE[1]
    assert rows[2][3] == PARTS[1] and rows[6][2] == ENTS_HO[1]
    assert rows[6][3] == PARTS[0]
    log('st5 material OK')

    print('P4415 selftest: all 5 checks passed', flush=True)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    default='selftest')
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    elif args.stage == 'smoke':
        import kv_bf_glm9 as _kv
        eng = _kv.Engine()
        rows = build_rows()
        for *_, s in rows[:4]:
            enc = eng.tok.encode(s, add_special_tokens=False)
            assert eng.tok.decode(enc) == s
        hid = eng.decoder.embed_tokens.weight.shape[1]
        s = capture_l21_inject(eng, [r[5] for r in rows[:4]],
                               np.zeros(hid, np.float32))
        assert np.isfinite(s).all()
        log(f'smoke OK shape={s.shape}')
    else:
        main()
