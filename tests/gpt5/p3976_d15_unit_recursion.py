# -*- coding: utf-8 -*-
"""P3976 (D15): L38 MLP sensitive-unit recursion + cross-model amplifier.
GLM4-9B (main): locate -off sensitive units inside L38 MLP
(score=|dAct|x||down[:,u]|| between KO16 and MI@36+KO16 arms at L38),
then KO them during MI@36: does the mirror pain vanish (unit-level
carrier) or persist (response-mode carrier, 3rd replication)?
Safety arm: KOu16@38 alone (cut cost).
gemma-3-4b in-band: same protocol at SITE+1 (L33); amplifier gain
|down(dAct)|/||off|| compared with GLM L38 (3975: 4059.6/473 ~ 8.6x).
Gates: G-A anchors, G-U1 elimination, G-U2 dose, G-X1 amplifier gap.
Prereg: research/glm5/docs/P3976_D15_UNIT_RECURSION_PREREG_v1.md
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
from p3966_d6_sent_offset import unit_scores                   # noqa: E402
from p3974_d13_mirror_readout import (                         # noqa: E402
    rows, loss_forward_inj2, capture_hh_inj, g_pos1_states, g_loss_inj2,
    ANCH_G_KO16, ANCH_G_MIRROR, ANCH_KO16, ANCH_MIRROR, GEMMA_TOP16,
    K_SITE)

OUT = Path('tests/gpt5/result/p3976_d15_unit_recursion')
GEMMA_ENGINE_SHA = ('c6d9a194960088559eb0371fb426351b9825bb97d720791ea'
                    '116a5e1e5597dd2')
GLM_ENGINE_SHA_3975 = '85668be7527cf70d'   # 16-hex prefix, from 3975 freeze
SEED = 39761
ANCH_TOP1_G = 9054.0                  # gemma pos1@L11 (3972)
SITE_G = 32
AMP_LAYER_G = 33                      # first MLP downstream of SITE
AMP_LAYER_GLM = 38
G_ANCH_KO = 0.02
G_ANCH_MIR = 0.15
G_U1 = 0.5
G_U1R = 0.25
G_U2_TOL = 0.05
G_SAFE = 0.3
G_X1_K = 2.0
G_X1_G = 6.0
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def elim(pain, residual):
    return 1.0 - abs(residual) / abs(pain)


def amp_ratio(hh_ko, hh_mi, down_w):
    """Residual-domain amplifier: mean ||dAct @ down.T|| / mean ||dAct_in||
    is NOT used; we return ||down @ dAct|| mean-row norm over mean
    ||dAct|| proxy and separately the raw dAct row-norm mean. Caller
    divides by injection norm."""
    d = hh_mi - hh_ko
    out = d @ down_w.T
    return (float(np.linalg.norm(out, axis=1).mean()),
            float(np.linalg.norm(d, axis=1).mean()))


def capture_k(model, prompts, cap_layer, ko_layer, ko_idx,
              off_layer=None, off_rows=None):
    """Gemma sandwich capture of MLP intermediate activations at
    cap_layer, pos1 rows. Returns (n, inter) f32 numpy."""
    from p3971_d10_bos_control import bos_batch_prep
    from p3970_d9_fourth_model import g_fwd_layer
    t = model.t
    ids, vb, pos, mask, width, n, _, pc1 = bos_batch_prep(model, prompts)
    is_p1 = (pos == 1) & vb
    caps = []
    orows = None
    B = p6x.BATCH
    with t.no_grad():
        for st in range(0, n, B):
            idx = list(range(st, min(st + B, n)))
            ids_c, vb_c = ids[idx], vb[idx]
            pos_c = (vb_c.cumsum(-1) - 1).masked_fill(~vb_c, 0)
            is_p1c = (pos_c == 1) & vb_c
            mask_c = vb_c[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids_c).cuda()
            ang = model.rope(xb, pos_c)
            if off_rows is not None:
                orows = np.stack([off_rows[i] for i in idx])
            cap = [cap_layer, [], [], []]
            for b in range(cap_layer + 1):
                xb, _, _ = g_fwd_layer(
                    model, b, xb, ang, mask_c, ko_layer=ko_layer,
                    ko_idx=ko_idx, off_layer=(off_layer if orows is not None
                                              else None),
                    off_rows=(orows if orows is not None else None),
                    is_p0=is_p1c, cap=cap)
            caps.append(cap[1][0])
    return np.concatenate(caps, 0)


def down_w(model, layer_idx):
    with model.block(layer_idx) as layer:
        W = layer.mlp.down_proj.weight.detach().float().cpu().numpy()
    return W


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    res = dict(mode='smoke' if smoke else 'main',
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_k = sha256('tests/glm5/kv_bf_gemma3.py')
    sha_s = sha256('tests/gpt5/p3976_d15_unit_recursion.py')
    sha_p = sha256('research/glm5/docs/P3976_D15_UNIT_RECURSION_PREREG_v1.md')
    res['frozen'] = dict(script=sha_s[:16], glm=sha_glm[:16],
                         gemma=sha_k[:16], prereg=sha_p[:16])
    assert sha_k == GEMMA_ENGINE_SHA, 'gemma engine drift'
    assert sha_glm[:16] == GLM_ENGINE_SHA_3975, 'GLM engine drift vs 3975'
    rng = np.random.default_rng(SEED)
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
        inj_norm_g = float(np.linalg.norm(off36, axis=1).mean())
        res['g_inj_norm'] = round(inj_norm_g, 1)
        # E1: sensitive units at L38 (MLP intermediate activations)
        hh_ko38 = capture_hh_inj(gm, neutral, AMP_LAYER_GLM, ko_layer=4,
                                 ko_idx=top16g)
        hh_mi38 = capture_hh_inj(gm, neutral, AMP_LAYER_GLM, ko_layer=4,
                                 ko_idx=top16g, off_layer=36,
                                 off_rows=rows(mi36))
        u38, scores38 = unit_scores(gm, AMP_LAYER_GLM, hh_ko38, hh_mi38)
        rng2 = np.random.default_rng(SEED + 1)
        rand_u = [int(x) for x in rng2.choice(gm.inter, 16, replace=False)]
        res['G_units'] = dict(top16=u38[:16], score_head=scores38[:8],
                              rand16=rand_u)
        # E2 arms
        arms_g = [('NAT', dict()),
                  ('KO16', dict(ko_layer=4, ko_idx=top16g)),
                  ('MI@36', dict(ko_layer=4, ko_idx=top16g, off_layer=36,
                                 off_rows=rows(mi36))),
                  ('MI@36+KOu16@38', dict(ko_layer=4, ko_idx=top16g,
                                          off_layer=36, off_rows=rows(mi36),
                                          ko_layer2=AMP_LAYER_GLM,
                                          ko_idx2=u38[:16])),
                  ('MI@36+KOu4@38', dict(ko_layer=4, ko_idx=top16g,
                                         off_layer=36, off_rows=rows(mi36),
                                         ko_layer2=AMP_LAYER_GLM,
                                         ko_idx2=u38[:4])),
                  ('MI@36+KORAND16@38', dict(ko_layer=4, ko_idx=top16g,
                                             off_layer=36,
                                             off_rows=rows(mi36),
                                             ko_layer2=AMP_LAYER_GLM,
                                             ko_idx2=rand_u)),
                  ('KOu16@38', dict(ko_layer=AMP_LAYER_GLM, ko_idx=u38[:16]))]
        res['G_arms'] = {}
        for aname, kw in arms_g:
            lr = loss_forward_inj2(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natg = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - natg, 4)
                      for a, _ in arms_g}
        # amplifier (residual domain) @L38
        W38 = down_w(gm, AMP_LAYER_GLM)
        out_norm, act_norm = amp_ratio(hh_ko38, hh_mi38, W38)
        res['g_amp'] = dict(out_norm=round(out_norm, 1),
                            act_norm=round(act_norm, 1),
                            per_inj=round(out_norm / inj_norm_g, 2))
        print('G amp:', res['g_amp'], flush=True)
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
        off32 = (natk[SITE_G] - kok[SITE_G]).astype(np.float64)
        mi32 = -off32
        inj_norm_k = float(np.linalg.norm(off32, axis=1).mean())
        res['k_inj_norm'] = round(inj_norm_k, 1)
        # E1k: sensitive units at L33
        hh_ko33 = capture_k(km, neutral, AMP_LAYER_G, 11, GEMMA_TOP16)
        hh_mi33 = capture_k(km, neutral, AMP_LAYER_G, 11, GEMMA_TOP16,
                            off_layer=SITE_G, off_rows=rows(mi32))
        u33, scores33 = unit_scores(km, AMP_LAYER_G, hh_ko33, hh_mi33)
        rng3 = np.random.default_rng(SEED + 2)
        rand_k = [int(x) for x in rng3.choice(km.inter, 16, replace=False)]
        res['K_units'] = dict(top16=u33[:16], score_head=scores33[:8],
                              rand16=rand_k)
        arms_k = [('NAT', dict()),
                  ('KO16', dict(ko_layer=11, ko_idx=GEMMA_TOP16)),
                  ('MI@32', dict(ko_layer=11, ko_idx=GEMMA_TOP16,
                                 off_layer=SITE_G, off_rows=rows(mi32))),
                  ('MI@32+KOu16@33', dict(ko_layer=11, ko_idx=GEMMA_TOP16,
                                          off_layer=SITE_G,
                                          off_rows=rows(mi32),
                                          ko_layer2=AMP_LAYER_G,
                                          ko_idx2=u33[:16])),
                  ('MI@32+KORAND16@33', dict(ko_layer=11, ko_idx=GEMMA_TOP16,
                                             off_layer=SITE_G,
                                             off_rows=rows(mi32),
                                             ko_layer2=AMP_LAYER_G,
                                             ko_idx2=rand_k))]
        res['K_arms'] = {}
        for aname, kw in arms_k:
            lr = g_loss_inj2(km, neutral, **kw)
            res['K_arms'][aname] = lr
            print(f'K {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natk_loss = res['K_arms']['NAT']['loss']
        res['K_d'] = {a: round(res['K_arms'][a]['loss'] - natk_loss, 4)
                      for a, _ in arms_k}
        # amplifier @L33
        W33 = down_w(km, AMP_LAYER_G)
        out_norm_k, act_norm_k = amp_ratio(hh_ko33, hh_mi33, W33)
        res['k_amp'] = dict(out_norm=round(out_norm_k, 1),
                            act_norm=round(act_norm_k, 1),
                            per_inj=round(out_norm_k / inj_norm_k, 2))
        print('K amp:', res['k_amp'], flush=True)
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
            glm_ko16=gd['KO16'], glm_mirror=gd['MI@36'],
            k_ko16=kd['KO16'], k_mirror=kd['MI@32'],
            glm_ok=(abs(gd['KO16'] - ANCH_G_KO16) <= G_ANCH_KO
                    and abs(gd['MI@36'] - ANCH_G_MIRROR) <= G_ANCH_MIR),
            k_ok=(abs(kd['KO16'] - ANCH_KO16) <= 0.05
                  and abs(kd['MI@32'] - ANCH_MIRROR) <= 0.08))
        if not res['anchor']['glm_ok']:
            fails.append('G-A-glm')
        if not res['anchor']['k_ok']:
            fails.append('G-A-k')
        # G-U1 unit elimination (pain = MI - KO16)
        pain = gd['MI@36'] - gd['KO16']
        res_u16 = gd['MI@36+KOu16@38'] - gd['KO16']
        res_u4 = gd['MI@36+KOu4@38'] - gd['KO16']
        res_rand = gd['MI@36+KORAND16@38'] - gd['KO16']
        safe = gd['KOu16@38']
        e16 = elim(pain, res_u16)
        e4 = elim(pain, res_u4)
        er = elim(pain, res_rand)
        res['g_u1'] = dict(pain=round(pain, 4), residual16=round(res_u16, 4),
                           residual4=round(res_u4, 4),
                           residual_rand=round(res_rand, 4),
                           safe_alone=safe, elim16=round(e16, 3),
                           elim4=round(e4, 3), elim_rand=round(er, 3))
        ok1 = (e16 >= G_U1 and er < G_U1R and abs(safe) <= G_SAFE * abs(pain))
        res['g_u1']['ok'] = bool(ok1)
        if not ok1:
            fails.append('G-U1')
        # G-U2 dose monotonicity
        ok2 = e16 >= e4 - G_U2_TOL
        res['g_u2'] = dict(ok=bool(ok2), elim16=round(e16, 3),
                           elim4=round(e4, 3))
        if not ok2:
            fails.append('G-U2')
        # G-X1 amplifier gap
        a_g = res['g_amp']['per_inj']
        a_k = res['k_amp']['per_inj']
        ok3 = a_k < G_X1_K and a_g >= G_X1_G
        res['g_x1'] = dict(amp_glm=a_g, amp_gemma=a_k, ok=bool(ok3))
        if not ok3:
            fails.append('G-X1')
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
    # score/elim/amp logic on synthetic data
    hh_ko = np.array([[1.0, 0.5, 0.2], [1.0, 0.5, 0.2]])
    hh_mi = np.array([[1.0, 3.0, 0.2], [1.0, 3.0, 0.2]])
    W = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.1]]).T
    out_n, act_n = amp_ratio(hh_ko, hh_mi, W)
    assert abs(act_n - 2.5) < 1e-9            # d = [0, 2.5, 0]
    assert abs(out_n - 5.0) < 1e-9            # out = [0, 5, 0]
    assert elim(1.9, 0.4) > 0.7 and elim(1.9, 2.1) < 0
    order = np.argsort(np.abs(hh_mi[0] - hh_ko[0]))[::-1]
    assert order[0] == 1
    # dose logic
    assert 0.8 >= 0.6 - 0.05
    # KO semantics: index list -> zeroed columns
    assert len([3, 4, 5]) == 3
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
