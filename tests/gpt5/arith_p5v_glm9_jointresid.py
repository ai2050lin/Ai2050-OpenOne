# -*- coding: utf-8 -*-
"""P5v (Phase 3882): joint-specific directions over colour marginal.

P5s showed joint16 and marg10 carry synchronously (indistinguishable).
Question: does the joint (noun2 x colour) class space contain causal
directions BEYOND the colour marginal span? Build V_jm = orthonormalized
residual of V_joint columns after projecting out span(V_marg); patch it.

Arms: MARG (anchor) / JOINT-RESID (V_jm) / RAND-JM (same-dim random).
WINDOWS = (32, 36).

Prereg: COLOUR_P5V_GLM9_JOINTRESID_PREREG_v1.md (gates frozen).
Verdicts: JOINT-SPECIFIC / JOINT-RESID-PARTIAL / JOINT-REDUNDANT /
RAND-CONFOUND / REPLICATION-FAIL / MATERIAL-WEAK / MACHINERY-FAIL.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import arith_p5f_glm9_bandmap as P5F  # noqa: E402  (forward_src_last)
import arith_p5h_glm9_twoobj as P5H  # noqa: E402  (gen_twoobj + floor)
import arith_p5j_glm9_jointspace as P5J  # noqa: E402  (space_topr, ids)
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p5c_glm9_attn_face import COLORS  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, delta_flip, flip_rate,
    run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5v_glm9_jointresid'
SEED = 38681
N = 200
WINDOWS = (32, 36)
SMOKE_WINDOWS = (36,)
SMOKE_N = 24
N_BLOCKS = 40
ONSET_FLIP = 0.5
WEAK_MIN = 0.1
R_JOINT = 16
RAND_SEED = 38821
RESID_NORM_MIN = 0.1


def joint_resid_space(V_joint, V_marg):
    """Residual of V_joint columns outside span(V_marg), orthonormalized.
    Returns (V_jm, k_jm, col_norms)."""
    Vj = np.asarray(V_joint, dtype=np.float64)
    Vm = np.asarray(V_marg, dtype=np.float64)
    R = Vj - Vm @ (Vm.T @ Vj)
    norms = np.linalg.norm(R, axis=0)
    keep = norms > RESID_NORM_MIN
    if not keep.any():
        return None, 0, norms
    Q, _ = np.linalg.qr(R[:, keep])
    return Q.copy(), Q.shape[1], norms


def rand_space(d, r, seed=RAND_SEED):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, r)))
    return Q.copy()


def capture_fixed(model, p_orig, windows):
    Hw = {w: [] for w in windows}
    LG_base = []
    with model.t.no_grad():
        for st in range(0, len(p_orig), BATCH):
            xb, ang, mask = prepare(model, p_orig[st:st + BATCH])
            for b in range(N_BLOCKS):
                xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                if b in windows:
                    Hw[b].append(xb[:, -1].float().cpu().numpy())
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG_base.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'capture packet {st // BATCH + 1}/'
                  f'{(len(p_orig) + BATCH - 1) // BATCH}', flush=True)
    Hw = {w: np.concatenate(v, 0) for w, v in Hw.items()}
    LGb = np.concatenate(LG_base, 0)
    for w in windows:
        sd = float(np.std(Hw[w], axis=0).max())
        nm = float(np.linalg.norm(Hw[w], axis=1).mean())
        assert sd > 0, f'rows identical at L{w} -> embedding capture bug'
        assert nm > 5.0, f'||Hw|| {nm} too small at L{w}'
        print(f'-- sanity L{w}: ||H|| {nm:.2f} row-std {sd:.4f}', flush=True)
    return Hw, LGb


def run_arm(model, p_orig, Hw_w, Hout_src, pairs, w, V, tok_tab, LGb):
    d_all = [Hout_src[pd['si']] - Hw_w[pd['i']] for pd in pairs]
    cap = float(np.mean([np.linalg.norm(V @ (V.T @ d)) /
                         max(np.linalg.norm(d), 1e-12) for d in d_all]))
    D = [V @ (V.T @ d) for d in d_all]
    LG = run_patch_at(model, p_orig, Hw_w, D, 1.0, pairs, w)
    dfs, fls = [], []
    for row, pd in enumerate(pairs):
        lg = LG[row, tok_tab]
        dfs.append(delta_flip(lg, LGb[pd['i']],
                              COLORS.index(pd['ci']), COLORS.index(pd['cj'])))
        fls.append(flip_rate(lg, COLORS.index(pd['ci']),
                             COLORS.index(pd['cj'])))
    return dict(flip=round(float(np.mean(fls)), 6),
                med=round(float(np.median(dfs)), 6), cap=round(cap, 4))


def verdict_from(floor_acc, m_max, r_max, k_jm, jr_max):
    if floor_acc < 0.8:
        return 'MATERIAL-WEAK'
    if m_max < ONSET_FLIP:
        return 'REPLICATION-FAIL'
    if r_max >= ONSET_FLIP:
        return 'RAND-CONFOUND'
    if jr_max >= ONSET_FLIP:
        return 'JOINT-SPECIFIC'
    if jr_max >= WEAK_MIN:
        return 'JOINT-RESID-PARTIAL'
    return 'JOINT-REDUNDANT'


def report(vname, floor, arms, k_jm, smoke):
    msgs = {
        'JOINT-SPECIFIC':
            ('JOINT-SPECIFIC（E2）：剔除颜色边际后的联合残差方向独立承载'
             '（flip≥0.5）——联合子空间含边际之外的因果有效结构，'
             '（noun×color）联合编码坐实。'),
        'JOINT-RESID-PARTIAL':
            ('JOINT-RESID-PARTIAL（E2）：联合残差方向部分承载（0.1-0.5）——'
             '边际外结构存在但非充分，如实并列。'),
        'JOINT-REDUNDANT':
            ('JOINT-REDUNDANT（E2）：联合残差方向不承载（或联合空间完全落入'
             '边际张成，k_jm=0）——P5s 的 joint16 1.000 系颜色边际承载的'
             '加细视图，联合结构本身无独立因果方向。'),
        'RAND-CONFOUND': ('RAND-CONFOUND：随机空间承载——机器异常。'),
        'REPLICATION-FAIL': ('REPLICATION-FAIL：颜色边际未复现承载——'
                             '机器/材料异常，判决不进账本。'),
        'MATERIAL-WEAK': ('MATERIAL-WEAK（E1）：地板低，判决不进账本。'),
        'MACHINERY-FAIL': ('MACHINERY-FAIL：捕获自检未过，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E2', msg=msgs[vname], smoke=smoke,
                phase=3882, prereg='COLOUR_P5V_GLM9_JOINTRESID_PREREG_v1.md',
                floor=floor, arms=arms, k_jm=k_jm)


def selftest():
    # 1) material identity
    ra_o, _, _ = P5H.gen_twoobj(20, seed=SEED)
    rb_o, _, _ = P5H.gen_twoobj(20, seed=SEED)
    assert [r['prompt'] for r in ra_o] == [r['prompt'] for r in rb_o]
    print('SELFTEST-1 material ok', flush=True)
    # 2) residual math: joint space containing marg span -> k_jm = 0
    rng = np.random.default_rng(3)
    B = rng.standard_normal((16, 6))
    Vm, _ = np.linalg.qr(B)                     # 6-dim marg span
    Vj = Vm[:, :3] @ rng.standard_normal((3, 5))   # inside span
    Vjm, k, norms = joint_resid_space(Vj, Vm)
    assert k == 0 and Vjm is None
    # joint with genuine extra directions
    extra = np.concatenate([np.eye(16)[:, 10:12],
                            np.zeros((16, 1))], axis=1)
    Vj2 = np.concatenate([Vm[:, :3], Vm[:, :3] * 0.1 + extra], axis=1)
    Vjm2, k2, _ = joint_resid_space(Vj2, Vm)
    assert k2 == 2 and np.allclose(Vjm2.T @ Vm, 0, atol=1e-8)
    print('SELFTEST-2 residual math ok', flush=True)
    # 3) sanity gate math
    H = np.ones((10, 8))
    assert float(np.std(H, axis=0).max()) == 0.0
    print('SELFTEST-3 sanity gate ok', flush=True)
    # 4) verdict tree
    assert verdict_from(1.0, 1.0, 0.0, 5, 0.7) == 'JOINT-SPECIFIC'
    assert verdict_from(1.0, 1.0, 0.0, 5, 0.3) == 'JOINT-RESID-PARTIAL'
    assert verdict_from(1.0, 1.0, 0.0, 5, 0.05) == 'JOINT-REDUNDANT'
    assert verdict_from(1.0, 1.0, 0.6, 0, 0.0) == 'RAND-CONFOUND'
    assert verdict_from(1.0, 0.3, 0.0, 5, 0.7) == 'REPLICATION-FAIL'
    assert verdict_from(0.5, 1.0, 0.0, 5, 0.7) == 'MATERIAL-WEAK'
    assert isinstance(report('JOINT-REDUNDANT', {}, {}, 0, True), dict)
    print('P5V-SELFTEST-OK', flush=True)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    n = SMOKE_N if smoke else N
    seed = SEED + 77 if smoke else SEED
    model = Engine()
    try:
        tok = model.tok
        orig, src, pairs = P5H.gen_twoobj(n, seed=seed)
        floor = P5H.colour_floor(model, orig, tok)
        print(f'floor: {floor}', flush=True)
        p_orig = [r['prompt'] for r in orig]
        p_src = [r['prompt'] for r in src]
        jids, _ = P5J.joint_class_ids(orig)
        cids = [COLORS.index(r['ci']) for r in orig]
        Hw, LGb = capture_fixed(model, p_orig, windows)
        tok_tab = np.array([tok.encode(' ' + c, add_special_tokens=False)[0]
                            for c in COLORS])

        arms = {}
        k_jm = None
        for w in windows:
            Hout_src = P5F.forward_src_last(model, p_src, w)
            Vm = colour_space(Hw[w], cids, classes=sorted(set(cids)))
            Vj, _ = P5J.space_topr(Hw[w], jids, R_JOINT)
            Vjm, k_jm_w, norms = joint_resid_space(Vj, Vm)
            if k_jm is None:
                k_jm = k_jm_w
            arms[f'marg_L{w}'] = run_arm(model, p_orig, Hw[w], Hout_src,
                                         pairs, w, Vm, tok_tab, LGb)
            print(f'-- L{w} marg: flip {arms[f"marg_L{w}"]["flip"]:.3f} '
                  f'cap {arms[f"marg_L{w}"]["cap"]:.3f}', flush=True)
            if Vjm is not None:
                arms[f'jointresid_L{w}'] = run_arm(
                    model, p_orig, Hw[w], Hout_src, pairs, w, Vjm, tok_tab,
                    LGb)
                arms[f'randjm_L{w}'] = run_arm(
                    model, p_orig, Hw[w], Hout_src, pairs, w,
                    rand_space(Hw[w].shape[1], k_jm_w), tok_tab, LGb)
                print(f'-- L{w} jointresid (k={k_jm_w}): flip '
                      f'{arms[f"jointresid_L{w}"]["flip"]:.3f} cap '
                      f'{arms[f"jointresid_L{w}"]["cap"]:.3f} | rand flip '
                      f'{arms[f"randjm_L{w}"]["flip"]:.3f}', flush=True)
            else:
                print(f'-- L{w}: k_jm=0 (joint space within marg span)',
                      flush=True)

        m_max = max(arms[f'marg_L{w}']['flip'] for w in windows)
        r_max = max((arms[f'randjm_L{w}']['flip'] for w in windows
                     if f'randjm_L{w}' in arms), default=0.0)
        jr_max = max((arms[f'jointresid_L{w}']['flip'] for w in windows
                      if f'jointresid_L{w}' in arms), default=0.0)
        vname = verdict_from(floor, m_max, r_max, k_jm, jr_max)
        body = report(vname, floor, arms, k_jm, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname} (k_jm={k_jm})', flush=True)
        print(f'GATES: marg={m_max:.3f} jointresid={jr_max:.3f} '
              f'rand={r_max:.3f}', flush=True)
        return body
    finally:
        model.close()
        gc.collect()


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
