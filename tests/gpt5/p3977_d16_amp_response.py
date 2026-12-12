# -*- coding: utf-8 -*-
"""P3977 (D16): amplifier response-function morphology.
Scan injection magnitude alpha in {0.25,0.5,1,2} along mirror (mi36,=-off)
and original (off36,+) directions at L36 (GLM, ko4/top16g anchor).
Two readouts per arm: (a) loss delta d(alpha); (b) amplifier output
Delta-out(alpha) = mean||down(hh_alpha)-down(hh_KO)|| at L38 with
per-injection gain per_inj(alpha)=Delta-out/(alpha*||off||).
Linearity expectation: r05=out(1)/out(0.5)=2; symmetry: out(-a)=out(+a).
gemma in-band: alpha=+-1 at SITE 32, capture @33, same gain metric.
Gates: G-A anchors, G-F1 nonlinearity, G-F2 sign asymmetry,
G-F3 cross-model gap, G-F4 loss V-shape interior minimum.
Prereg: research/glm5/docs/P3977_D16_AMP_RESPONSE_PREREG_v1.md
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
from p3974_d13_mirror_readout import (                         # noqa: E402
    rows, loss_forward_inj2, capture_hh_inj, g_pos1_states, g_loss_inj2,
    ANCH_G_KO16, ANCH_G_MIRROR, ANCH_KO16, ANCH_MIRROR, GEMMA_TOP16,
    K_SITE)
from p3976_d15_unit_recursion import capture_k, down_w, amp_ratio  # noqa

OUT = Path('tests/gpt5/result/p3977_d16_amp_response')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
GEMMA_ENGINE_SHA = ('c6d9a194960088559eb0371fb426351b9825bb97d720791ea'
                    '116a5e1e5597dd2')
ALPHAS = [0.25, 0.5, 1.0, 2.0]
G_ANCH_KO = 0.02
G_ANCH_MIR = 0.15
G_ZERO = 0.02
G_F1 = 0.25            # |r05-2|/2 >= 0.25
G_F3_K = 1.0
G_F3_G = 5.0
AMP_LAYER_GLM = 38
AMP_LAYER_G = 33
SEED = 39771
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    res = dict(mode='smoke' if smoke else 'main',
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_k = sha256('tests/glm5/kv_bf_gemma3.py')
    res['frozen'] = dict(
        script=sha256('tests/gpt5/p3977_d16_amp_response.py')[:16],
        glm=sha_glm[:16], gemma=sha_k[:16],
        prereg=sha256('research/glm5/docs/P3977_D16_AMP_RESPONSE_PREREG_'
                      'v1.md')[:16])
    assert sha_glm == GLM_ENGINE_SHA, 'GLM engine drift'
    assert sha_k == GEMMA_ENGINE_SHA, 'gemma engine drift'
    # ================= PART G: GLM4-9B =================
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
        gko = pos0_states3(gm, enc_g, len(gm.layers), ko_layer=4,
                           ko_idx=top16g)
        off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
        mi36 = -off36
        inj_norm = float(np.linalg.norm(off36, axis=1).mean())
        res['g_inj_norm'] = round(inj_norm, 1)
        arms = [('NAT', dict()), ('KO16', dict(ko_layer=4, ko_idx=top16g))]
        for a in ALPHAS:
            arms.append((f'MI@{a}', dict(ko_layer=4, ko_idx=top16g,
                                         off_layer=36,
                                         off_rows=rows(a * mi36))))
        for a in ALPHAS:
            arms.append((f'PI@{a}', dict(ko_layer=4, ko_idx=top16g,
                                         off_layer=36,
                                         off_rows=rows(a * off36))))
        arms.append(('ZERO', dict(ko_layer=4, ko_idx=top16g, off_layer=36,
                                  off_rows=rows(0 * mi36))))
        res['G_arms'] = {}
        for aname, kw in arms:
            lr = loss_forward_inj2(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natg = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - natg, 4)
                      for a, _ in arms}
        # amplifier output capture at L38
        hh_ko = capture_hh_inj(gm, neutral, AMP_LAYER_GLM, ko_layer=4,
                               ko_idx=top16g)
        W38 = down_w(gm, AMP_LAYER_GLM)
        res['G_out'] = {}
        for label, vec in [('MI', mi36), ('PI', off36)]:
            for a in ALPHAS:
                hh_a = capture_hh_inj(gm, neutral, AMP_LAYER_GLM,
                                      ko_layer=4, ko_idx=top16g,
                                      off_layer=36, off_rows=rows(a * vec))
                out_n, act_n = amp_ratio(hh_ko, hh_a, W38)
                res['G_out'][f'{label}@{a}'] = dict(
                    out=round(out_n, 1), act=round(act_n, 1))
                print(f'G cap {label}@{a}: out={out_n:.1f} '
                      f'({time.time() - T0:.0f}s)', flush=True)
        # ZERO capture sanity
        hh_z = capture_hh_inj(gm, neutral, AMP_LAYER_GLM, ko_layer=4,
                              ko_idx=top16g, off_layer=36,
                              off_rows=rows(0 * mi36))
        res['G_zero_out'] = round(amp_ratio(hh_ko, hh_z, W38)[0], 3)
    finally:
        gm.close()
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    # ================= PART K: gemma-3-4b in-band =================
    from kv_bf_gemma3 import Engine as KEngine
    km = KEngine()
    try:
        assert km.tok.bos_token_id == 2 and len(km.layers) == 34
        natk = g_pos1_states(km, neutral, len(km.layers))
        kok = g_pos1_states(km, neutral, len(km.layers), ko_layer=11,
                            ko_idx=GEMMA_TOP16)
        off32 = (natk[K_SITE] - kok[K_SITE]).astype(np.float64)
        mi32 = -off32
        inj_norm_k = float(np.linalg.norm(off32, axis=1).mean())
        res['k_inj_norm'] = round(inj_norm_k, 1)
        arms_k = [('NAT', dict()),
                  ('KO16', dict(ko_layer=11, ko_idx=GEMMA_TOP16)),
                  ('MI@1', dict(ko_layer=11, ko_idx=GEMMA_TOP16,
                                off_layer=K_SITE, off_rows=rows(mi32))),
                  ('PI@1', dict(ko_layer=11, ko_idx=GEMMA_TOP16,
                                off_layer=K_SITE, off_rows=rows(off32)))]
        res['K_arms'] = {}
        for aname, kw in arms_k:
            lr = g_loss_inj2(km, neutral, **kw)
            res['K_arms'][aname] = lr
            print(f'K {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natk_loss = res['K_arms']['NAT']['loss']
        res['K_d'] = {a: round(res['K_arms'][a]['loss'] - natk_loss, 4)
                      for a, _ in arms_k}
        # amplifier capture at L33
        hh_kok = capture_k(km, neutral, AMP_LAYER_G, 11, GEMMA_TOP16)
        W33 = down_w(km, AMP_LAYER_G)
        res['K_out'] = {}
        for label, vec in [('MI', mi32), ('PI', off32)]:
            hh_a = capture_k(km, neutral, AMP_LAYER_G, 11, GEMMA_TOP16,
                             off_layer=K_SITE, off_rows=rows(vec))
            out_n, act_n = amp_ratio(hh_kok, hh_a, W33)
            res['K_out'][f'{label}@1'] = dict(out=round(out_n, 1),
                                              act=round(act_n, 1))
            print(f'K cap {label}@1: out={out_n:.1f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
    finally:
        km.close()
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    # ================= verdicts =================
    fails = []
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    if not smoke:
        gd, kd = res['G_d'], res['K_d']
        # G-A anchors
        res['anchor'] = dict(
            glm_ko16=gd['KO16'], glm_mi1=gd['MI@1.0'],
            k_ko16=kd['KO16'], k_mi1=kd['MI@1'],
            zero=gd['ZERO'],
            glm_ok=(abs(gd['KO16'] - ANCH_G_KO16) <= G_ANCH_KO
                    and abs(gd['MI@1.0'] - ANCH_G_MIRROR) <= G_ANCH_MIR),
            k_ok=(abs(kd['KO16'] - ANCH_KO16) <= 0.05
                  and abs(kd['MI@1'] - ANCH_MIRROR) <= 0.08),
            zero_ok=abs(res['G_arms']['ZERO']['loss']
                        - res['G_arms']['KO16']['loss']) <= G_ZERO)
        if not (res['anchor']['glm_ok'] and res['anchor']['k_ok']
                and res['anchor']['zero_ok']):
            fails.append('G-A')
        # G-F1 nonlinearity (mirror direction)
        out = res['G_out']
        r05 = out['MI@1.0']['out'] / max(out['MI@0.5']['out'], 1e-6)
        dev = abs(r05 - 2.0) / 2.0
        res['g_f1'] = dict(r05=round(r05, 3), dev=round(dev, 3),
                           ok=bool(dev >= G_F1))
        if dev < G_F1:
            fails.append('G-F1')
        # G-F2 sign asymmetry at alpha=1
        asym = out['MI@1.0']['out'] / max(out['PI@1.0']['out'], 1e-6)
        ok2 = asym >= 1.5 or asym <= 1 / 1.5
        res['g_f2'] = dict(asym=round(asym, 3), ok=bool(ok2))
        if not ok2:
            fails.append('G-F2')
        # G-F3 cross-model gain gap
        pg_m = out['MI@1.0']['out'] / inj_norm
        pg_p = out['PI@1.0']['out'] / inj_norm
        pk_m = res['K_out']['MI@1']['out'] / inj_norm_k
        pk_p = res['K_out']['PI@1']['out'] / inj_norm_k
        ok3 = max(pk_m, pk_p) < G_F3_K and max(pg_m, pg_p) >= G_F3_G
        res['g_f3'] = dict(glm_m=round(pg_m, 2), glm_p=round(pg_p, 2),
                           k_m=round(pk_m, 3), k_p=round(pk_p, 3),
                           ok=bool(ok3))
        if not ok3:
            fails.append('G-F3')
        # G-F4 loss V-shape interior minimum (mirror branch)
        curve = {a: gd[f'MI@{a}'] for a in ALPHAS}
        amin = min(curve, key=lambda a: curve[a])
        ok4 = amin in (0.25, 0.5, 1.0)
        res['g_f4'] = dict(curve=curve, argmin=amin, ok=bool(ok4))
        if not ok4:
            fails.append('G-F4')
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
    # gain/linearity/asymmetry formulas on synthetic curves
    out = {0.5: 100.0, 1.0: 260.0}          # superlinear: r05=2.6
    r05 = out[1.0] / out[0.5]
    assert abs(abs(r05 - 2.0) / 2.0 - 0.3) < 1e-9
    assert abs(260.0 / 100.0 - 2.6) < 1e-9
    # symmetry check boundaries
    assert (2.0 >= 1.5) and (0.5 <= 1 / 1.5)
    assert not (1.2 >= 1.5 or 1.2 <= 1 / 1.5)
    # interior minimum detection
    curve = {0.25: 1.5, 0.5: 0.9, 1.0: 1.2, 2.0: 1.4}
    assert min(curve, key=lambda a: curve[a]) in (0.25, 0.5, 1.0)
    curve2 = {0.25: 0.8, 0.5: 0.9, 1.0: 1.2, 2.0: 1.4}
    assert min(curve2, key=lambda a: curve2[a]) == 0.25
    # alpha scaling: norm of scaled rows scales linearly
    v = np.array([[3.0, 4.0]])
    assert abs(np.linalg.norm(0.5 * v) - 0.5 * 5.0) < 1e-9
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
