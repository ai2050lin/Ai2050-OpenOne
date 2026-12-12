"""P3983 / D20b: deviation decomposition (act/up), per-group clamps
(OPEN5/GAIN3), and locating the residual ~31% carrier.

Part1: capture NAT + MI@1 pre-MLP h at L38; identity split
  dHH = (act_i-act_n)*up_n + act_n*(up_i-up_n) + (act_i-act_n)*(up_i-up_n)
Part2: MI@1 + clamp OPEN5 / GAIN3 hh back to NAT baseline.
Part3: MI@1 + KO@L38 rand16 (dual-site), and TOP16+RAND16.
Frozen lists from 3979/3982 (do not edit).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL, energy_order       # noqa: E402
import p6x_mlp_carrier as p6x                                  # noqa: E402
from p3964_d4_dose_hetero import pos0_states3                  # noqa: E402
from p3974_d13_mirror_readout import (rows, loss_forward_inj2,  # noqa: E402
                                      capture_hh_inj)
from p3979_d18_clamp_params import capture_h_pre_inj           # noqa: E402
from p3982_d20_upfreeze import loss_freeze_hh                  # noqa: E402

OUT = Path('tests/gpt5/result/p3983_d20b_decomp')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = 'e5d7117f0c100f84'
TOP16 = [4131, 1643, 7361, 7887, 12551, 62, 11392, 13637, 2031, 722,
         11864, 424, 5462, 1799, 11557, 11991]
CLAMP8 = [7887, 11392, 2031, 11864, 424, 5462, 11557, 11991]
OPEN5 = [7361, 62, 13637, 722, 1799]
GAIN3 = [4131, 1643, 12551]
RAND16 = [3473, 976, 5847, 5047, 4392, 14, 10757, 11382, 7266, 5071,
          10170, 11695, 2423, 5210, 11243, 11386]
AMP_LAYER = 38
KO_LAYER = 4
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
G_P2_MIN = 0.15        # GAIN3 (3 units) must remove >=15%
G_P2_DOM = True        # and > FOPEN rate
G_P3_GAP = 0.10        # KR38 rate - FU16 rate (0.694) >= 10 pts
FU16_REF = 0.694       # frozen 3982 main
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def silu(x):
    return x / (1.0 + np.exp(-x))


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    n_mat = len(neutral)
    res = dict(mode='smoke' if smoke else 'main', n_mat=n_mat,
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_p = sha256('research/glm5/docs/P3983_D20B_DECOMP_PREREG_'
                   'v1.md')
    res['frozen'] = dict(script=sha256(__file__)[:16], glm=sha_glm[:16],
                         prereg=sha_p[:16])
    assert sha_glm == GLM_ENGINE_SHA, 'GLM engine drift'
    assert sha_p[:16] == PREREG_SHA, 'prereg drift'
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    try:
        import p6c_isa_expanded as p6cA
        mat_iso = p6x.true_material(p6cA, gm, False)['iso']
        eo = energy_order(gm, mat_iso, 8833)
        assert int(eo[0]) == 8833
        top16g = [int(x) for x in eo[:16]]
        enc_g = [gm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        gnat = pos0_states3(gm, enc_g, len(gm.layers))
        gko = pos0_states3(gm, enc_g, len(gm.layers), ko_layer=KO_LAYER,
                           ko_idx=top16g)
        off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
        mi = -off36
        res['g_inj_norm'] = round(
            float(np.linalg.norm(mi, axis=1).mean()), 1)
        with gm.block(AMP_LAYER) as layer:
            Wg = layer.mlp.gate_up_proj.weight.detach().float().cpu()\
                .numpy()
        inter = Wg.shape[0] // 2
        Wgate, Wup = Wg[:inter], Wg[inter:]
        # ---------- anchors ----------
        arms = [('NAT', dict()),
                ('KO16', dict(ko_layer=KO_LAYER, ko_idx=top16g)),
                ('ZERO', dict(ko_layer=KO_LAYER, ko_idx=top16g,
                              off_layer=36, off_rows=rows(0 * mi))),
                ('MI@1', dict(ko_layer=KO_LAYER, ko_idx=top16g,
                              off_layer=36, off_rows=rows(1.0 * mi)))]
        res['G_arms'] = {}
        for aname, kw in arms:
            lr = loss_forward_inj2(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'A {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natg = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - natg, 4)
                      for a, _ in arms}
        # ---------- Part1: captures + identity decomposition ----------
        h_nat = capture_h_pre_inj(gm, neutral, AMP_LAYER)
        h_inj = capture_h_pre_inj(gm, neutral, AMP_LAYER,
                                  ko_layer=KO_LAYER, ko_idx=top16g,
                                  off_layer=36, off_rows=rows(1.0 * mi))
        hh_nat = capture_hh_inj(gm, neutral, AMP_LAYER)
        a_n = silu(h_nat.astype(np.float64) @ Wgate.T)
        a_i = silu(h_inj.astype(np.float64) @ Wgate.T)
        u_n = h_nat.astype(np.float64) @ Wup.T
        u_i = h_inj.astype(np.float64) @ Wup.T
        act_term = (a_i - a_n) * u_n
        up_term = a_n * (u_i - u_n)
        x_term = (a_i - a_n) * (u_i - u_n)
        dhh = a_i * u_i - a_n * u_n
        ident = float(np.abs(act_term + up_term + x_term
                             - dhh).max())
        res['identity_max_err'] = round(ident, 6)
        assert ident < 1e-6, 'decomposition identity broken'
        groups = dict(CLAMP8=CLAMP8, OPEN5=OPEN5, GAIN3=GAIN3)
        decomp = {}
        for gname, units in groups.items():
            tot = float(np.abs(dhh[:, units]).sum())
            decomp[gname] = dict(
                dhh_L1=round(tot, 1),
                act_pct=round(float(np.abs(act_term[:, units]).sum()
                                    / max(tot, 1e-9)), 4),
                up_pct=round(float(np.abs(up_term[:, units]).sum()
                                   / max(tot, 1e-9)), 4),
                x_pct=round(float(np.abs(x_term[:, units]).sum()
                                  / max(tot, 1e-9)), 4),
                per_unit=[round(float(np.abs(dhh[:, u]).mean()), 1)
                          for u in units])
        res['decomp'] = decomp
        print(f'P1 decomposition done, identity_err={ident:.2e} '
              f'({time.time() - T0:.0f}s)', flush=True)
        # ---------- Part2: per-group clamps under MI@1 ----------
        fz = {}
        for tag, units in [('FOPEN', OPEN5), ('FGAIN', GAIN3)]:
            lr = loss_freeze_hh(gm, neutral, KO_LAYER, top16g, 36,
                                rows(1.0 * mi), AMP_LAYER, units,
                                hh_nat[:, units])
            fz[tag] = round(lr['loss'] - natg, 4)
            print(f'P2 {tag}: d={fz[tag]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['freeze_d'] = fz
        # ---------- Part3: residual 31% localization ----------
        kr = {}
        lr = loss_forward_inj2(gm, neutral, ko_layer=KO_LAYER,
                               ko_idx=top16g, ko_layer2=AMP_LAYER,
                               ko_idx2=RAND16, off_layer=36,
                               off_rows=rows(1.0 * mi))
        kr['KR38_rand'] = round(lr['loss'] - natg, 4)
        lr = loss_forward_inj2(gm, neutral, ko_layer=KO_LAYER,
                               ko_idx=top16g, ko_layer2=AMP_LAYER,
                               ko_idx2=TOP16 + RAND16, off_layer=36,
                               off_rows=rows(1.0 * mi))
        kr['KR38_all'] = round(lr['loss'] - natg, 4)
        res['kr38_d'] = kr
        print(f'P3 KR38 done ({time.time() - T0:.0f}s)', flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    # ---------- verdicts ----------
    fails = []
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    if not smoke:
        gd = res['G_d']
        res['anchor'] = dict(
            ko16=gd['KO16'], mi1=gd['MI@1'], zero=gd['ZERO'],
            ok=(abs(gd['KO16'] - ANCH_KO) <= 0.02
                and abs(gd['MI@1'] - ANCH_MIR) <= 0.15
                and abs(res['G_arms']['ZERO']['loss']
                        - res['G_arms']['KO16']['loss']) <= 0.02))
        if not res['anchor']['ok']:
            fails.append('G-A')
        mir = gd['MI@1']
        fgain_rate = (mir - res['freeze_d']['FGAIN']) / mir
        fopen_rate = (mir - res['freeze_d']['FOPEN']) / mir
        res['g_p2'] = dict(fgain_rate=round(fgain_rate, 4),
                           fopen_rate=round(fopen_rate, 4),
                           ok=bool(fgain_rate >= G_P2_MIN
                                   and fgain_rate > fopen_rate))
        if not res['g_p2']['ok']:
            fails.append('G-P2')
        kr_rate = (mir - res['kr38_d']['KR38_rand']) / mir
        gap = kr_rate - FU16_REF
        res['g_p3'] = dict(kr_rand_rate=round(kr_rate, 4),
                           gap_vs_fu16=round(gap, 4),
                           kr_all_d=res['kr38_d']['KR38_all'],
                           ok=bool(gap >= G_P3_GAP))
        if not res['g_p3']['ok']:
            fails.append('G-P3')
        res['verdict'] = ('ALL-PASS' if not fails
                          else 'FAILED [' + ', '.join(fails) + ']')
    else:
        res['verdict'] = 'SMOKE'
    res['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'report.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print('VERDICT:', res['verdict'], f'wall={res["wall_min"]}min',
          flush=True)
    return res


def selftest():
    # identity decomposition on random arrays
    rng = np.random.default_rng(0)
    a_n, a_i = rng.normal(size=(4, 6)), rng.normal(size=(4, 6))
    u_n, u_i = rng.normal(size=(4, 6)), rng.normal(size=(4, 6))
    act_t = (a_i - a_n) * u_n
    up_t = a_n * (u_i - u_n)
    x_t = (a_i - a_n) * (u_i - u_n)
    dhh = a_i * u_i - a_n * u_n
    assert np.abs(act_t + up_t + x_t - dhh).max() < 1e-12
    assert silu(np.array([0.0]))[0] == 0.0
    assert sorted(GAIN3) == sorted([4131, 1643, 12551])
    assert len(OPEN5) == 5 and len(RAND16) == 16
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
