# -*- coding: utf-8 -*-
"""P5aj (Phase 3898): supervised-rewrite cross-domain test.

P5ab/P5af showed the arithmetic domain actively repairs an L29 u_cj
injection (MARGIN-RESTORED; repair window persists through L33). This
phase ports the protocol to the retrieval domain (two-object colour,
P5ad/ae material) to test whether supervised rewriting is cross-domain.

Arms: CJ29 / CJ29_B2 / RAND29 / R30-R33 multi-site re-injection;
dense margin trajectory L29-38 via the colour lens (cids).

Prereg: COLOUR_P5AJ_GLM9_REWRITEXDOM_PREREG_v1.md (gates frozen).
Verdicts: INJECTION-PROPAGATES / REPAIR-CROSS-CONFIRMED /
REPAIR-CROSS-BOUNDARY-Lxx / REWRITE-CROSS-MIXED /
REPLICATION-DRIFT / MACHINERY-FAIL.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import arith_p5h_glm9_twoobj as P5H  # noqa: E402
import unaided_colour_p5c_glm9_attn_face as P5C  # noqa: E402
import arith_p5x_glm9_dualwin as P5X  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import prepare, forward_blocks, BATCH  # noqa: E402,E501

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5aj_glm9_rewritexdom'
SEED = 38681
N = 200
SMOKE_N = 24
N_BLOCKS = 40
W_EARLY = 29
REINJ_BLOCKS = (30, 31, 32, 33)
CAP_WINDOWS = (29, 30, 31, 32, 33)
TRAJ_BLOCKS = tuple(range(29, 39))
BETAS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
CAL_TARGET = -1.0
FLOOR_GATE = 0.8
RAND_GATE = 0.10
CAL_GATE = -0.5
PROPAGATE_GATE = 0.50
RESTORE_GATE = 0.15


def verdict_from(floor_acc, frand, m29, f29, fl_reinj):
    if floor_acc < FLOOR_GATE:
        return 'REPLICATION-DRIFT'
    if frand > RAND_GATE:
        return 'MACHINERY-FAIL'
    if m29 > CAL_GATE:
        return 'MACHINERY-FAIL'
    if f29 >= PROPAGATE_GATE:
        return 'INJECTION-PROPAGATES'
    if f29 > 0.30:
        return 'REWRITE-CROSS-MIXED'   # CJ29 itself partially penetrates
    repaired = [b for b in REINJ_BLOCKS if fl_reinj[str(b)] <= RESTORE_GATE]
    if not repaired:
        return 'REWRITE-CROSS-MIXED'
    if repaired[-1] == REINJ_BLOCKS[-1]:
        return 'REPAIR-CROSS-CONFIRMED'
    return f'REPAIR-CROSS-BOUNDARY-L{repaired[-1]}'


def report(vname, arms, beta, marg_traj, sanity, smoke):
    msgs = {
        'INJECTION-PROPAGATES':
            ('INJECTION-PROPAGATES（E2）：检索域 L29 注入 u_cj 直接穿透'
             '（flip≥0.50）——检索域 margin 表现为 commitment 类变量，'
             '与算术域 MARGIN-RESTORED 形成实质域差异；监督重写不跨域。'),
        'REPAIR-CROSS-CONFIRMED':
            ('REPAIR-CROSS-CONFIRMED（E2）：检索域重注入臂全部被修复'
             '——监督重写跨域存在，与算术域同构（延续至 L33 之后）。'),
        'REPAIR-CROSS-BOUNDARY':
            ('REPAIR-CROSS-BOUNDARY（E2）：检索域修复计算活跃至边界块，'
             '其后重注入穿透——监督重写跨域存在但窗口边界不同。'),
        'REWRITE-CROSS-MIXED':
            ('REWRITE-CROSS-MIXED（E2）：部分修复/部分穿透，无法单义'
             '归因。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：floor<0.8——判决不进账本。'),
        'MACHINERY-FAIL':
            ('MACHINERY-FAIL：rand 对照超门 / 校准未反转 margin——'
             '判决不进账本。'),
    }
    key = vname if vname in msgs else 'REPAIR-CROSS-BOUNDARY'
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[key], smoke=smoke,
                phase=3898,
                prereg='COLOUR_P5AJ_GLM9_REWRITEXDOM_PREREG_v1.md',
                arms=arms, beta=beta, margin_trajectory=marg_traj,
                sanity=sanity)


def lens_colour_margin(H, cids, ci_idx, cj_idx, model):
    import torch
    norm_mod = model.decoder.norm
    p = next(norm_mod.parameters())
    xb_t = torch.from_numpy(np.ascontiguousarray(H)).to(
        p.device, dtype=p.dtype)
    with model.t.no_grad():
        lg = model.model.lm_head(norm_mod(xb_t))
    lg = lg.detach().cpu().float().numpy()[:, cids]
    mgs = [float(lg[row, ci_idx[row]] - lg[row, cj_idx[row]])
           for row in range(len(ci_idx))]
    return round(float(np.median(mgs)), 4)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n = SMOKE_N if smoke else N
    rows_o, rows_s, pairs = P5H.gen_twoobj(n, seed=SEED)
    model = Engine()
    try:
        tok = model.tok
        p_orig = [r['prompt'] for r in rows_o]
        ci_idx = [P5C.COLORS.index(r['ci']) for r in rows_o]
        cj_idx = [P5C.COLORS.index(pd['cj']) for pd in pairs]
        cids = np.array([tok.encode(' ' + c, add_special_tokens=False)[0]
                         for c in P5C.COLORS])

        print('== Pass A: natural capture ==', flush=True)
        Hn, LG_nat = P5X.capture_nat(model, p_orig, CAP_WINDOWS)

        sanity = {}
        for w in CAP_WINDOWS:
            H = Hn[w]
            sd = float(H.std(axis=0).max())
            nn = float(np.linalg.norm(H, axis=1).mean())
            sanity[f'L{w}'] = dict(std=round(sd, 4), norm=round(nn, 2))
            assert sd > 0 and nn > 5, (w, sd, nn)

        floor = P5H.colour_floor(model, rows_o, tok)
        f_acc = floor['acc'] if isinstance(floor, dict) else float(floor)
        print(f'floor: {floor}', flush=True)

        # unembedding rows for the wrong-answer colour of each pair
        W = model.model.lm_head.weight.detach()
        WU = np.stack([W[cids[cj]].float().cpu().numpy() for cj in cj_idx])
        m_nat29 = lens_colour_margin(Hn[W_EARLY], cids, ci_idx, cj_idx,
                                     model)
        print(f'-- natural L29 margin {m_nat29:.4f}', flush=True)

        beta29 = None
        for b in BETAS:
            D = np.stack([b * WU[row] /
                          max(np.linalg.norm(WU[row]), 1e-12)
                          for row in range(len(pairs))])
            m = lens_colour_margin(Hn[W_EARLY] + D, cids, ci_idx, cj_idx,
                                   model)
            print(f'-- cal beta {b}: margin {m:.4f}', flush=True)
            if m <= CAL_TARGET:
                beta29 = b
                break
        if beta29 is None:
            beta29 = BETAS[-1]
            print('-- calibration missed target; using largest', flush=True)

        rng = np.random.default_rng(SEED)
        rv = rng.standard_normal(Hn[W_EARLY].shape[1])
        rv = rv / max(np.linalg.norm(rv), 1e-12)

        D29 = np.stack([beta29 * WU[row] /
                        max(np.linalg.norm(WU[row]), 1e-12)
                        for row in range(len(pairs))])
        DR = np.stack([beta29 * rv] * len(pairs))
        ZV = np.zeros((Hn[W_EARLY].shape[1], 1))

        arms, marg_traj = {}, {}
        configs = {
            'CJ29': ([dict(w=W_EARLY, H=Hn[W_EARLY], D=D29, V=ZV)],
                     TRAJ_BLOCKS),
            'CJ29_B2': ([dict(w=W_EARLY, H=Hn[W_EARLY], D=D29 * 2, V=ZV)],
                        ()),
            'RAND29': ([dict(w=W_EARLY, H=Hn[W_EARLY], D=DR, V=ZV)], ()),
        }
        for b in REINJ_BLOCKS:
            configs[f'R{b}'] = (
                [dict(w=W_EARLY, H=Hn[W_EARLY], D=D29, V=ZV),
                 dict(w=b, H=Hn[b], D=D29, V=ZV)], ())

        for name, (sites, cap) in configs.items():
            LG, caps = P5X.run_arms(model, p_orig, pairs, sites, cap)
            fls = []
            for row, pd in enumerate(pairs):
                sub = LG[row, cids]
                fls.append(int(int(np.argmax(sub)) == cj_idx[row]))
            arms[name] = dict(flip=round(float(np.mean(fls)), 6))
            if name == 'CJ29':
                m29 = lens_colour_margin(caps[W_EARLY], cids, ci_idx,
                                         cj_idx, model)
                marg_traj = {str(bb): lens_colour_margin(
                    caps[bb], cids, ci_idx, cj_idx, model)
                    for bb in cap if bb != W_EARLY}
                print(f'-- CJ29 patched-site margin {m29:.4f}', flush=True)
                print(f'-- dense margin trajectory {marg_traj}', flush=True)
            print(f'-- {name}: flip {arms[name]["flip"]:.4f}', flush=True)

        fl_reinj = {str(b): arms[f'R{b}']['flip'] for b in REINJ_BLOCKS}
        vname = verdict_from(f_acc, arms['RAND29']['flip'], m29,
                             arms['CJ29']['flip'], fl_reinj)
        body = report(vname, arms, beta29,
                      dict(natural_L29=m_nat29, patched_site_L29=m29,
                           **marg_traj),
                      dict(floor=floor, capture=sanity), smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: f29=%.3f frand=%.3f m29=%.3f reinj=%s beta29=%s' % (
            arms['CJ29']['flip'], arms['RAND29']['flip'], m29,
            fl_reinj, beta29), flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    # 1) verdict tree
    assert verdict_from(1.0, 0.0, -1.5, 0.9,
                        {'30': 0.9, '31': 0.9, '32': 0.9, '33': 0.9}) \
        == 'INJECTION-PROPAGATES'
    assert verdict_from(1.0, 0.0, -1.5, 0.05,
                        {'30': 0.05, '31': 0.05, '32': 0.05, '33': 0.05}) \
        == 'REPAIR-CROSS-CONFIRMED'
    assert verdict_from(1.0, 0.0, -1.5, 0.05,
                        {'30': 0.05, '31': 0.05, '32': 0.9, '33': 0.9}) \
        == 'REPAIR-CROSS-BOUNDARY-L31'
    assert verdict_from(1.0, 0.0, -1.5, 0.4,
                        {'30': 0.05, '31': 0.4, '32': 0.9, '33': 0.9}) \
        == 'REWRITE-CROSS-MIXED'
    assert verdict_from(1.0, 0.0, -1.5, 0.4,
                        {'30': 0.9, '31': 0.9, '32': 0.9, '33': 0.9}) \
        == 'REWRITE-CROSS-MIXED'
    assert verdict_from(0.5, 0.0, -1.5, 0.05,
                        {'30': 0.9, '31': 0.9, '32': 0.9, '33': 0.9}) \
        == 'REPLICATION-DRIFT'
    assert verdict_from(1.0, 0.3, -1.5, 0.05,
                        {'30': 0.9, '31': 0.9, '32': 0.9, '33': 0.9}) \
        == 'MACHINERY-FAIL'
    assert verdict_from(1.0, 0.0, 0.2, 0.05,
                        {'30': 0.9, '31': 0.9, '32': 0.9, '33': 0.9}) \
        == 'MACHINERY-FAIL'
    # 2) flip semantics: argmax over cids == cj -> flipped (1)
    sub = np.array([0.1, 2.0, 0.3, 0.2])
    assert int(int(np.argmax(sub)) == 1) == 1
    # 3) report shape
    assert isinstance(report('REPAIR-CROSS-BOUNDARY-L31', {}, 2.0, {}, {},
                             True), dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
