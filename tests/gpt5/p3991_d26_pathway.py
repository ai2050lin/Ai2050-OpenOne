"""P3991 / D26: causal pathway tests for the parameter-level alignments
found in 3988.

A (captures, hh@38 pos0, KO16+MI@1): MI base, H4IN=[30,1,19,11]
(#4131 readout heads), R4IN (4 smallest wg-head-blocks of #4131,
deterministic rule), H14, H25.
Loss arms: NAT/KO16/ZERO/MI@1 anchors + H14_MI repro (eff 0.0592) +
H4IN_MI/R4IN_MI + pairs (14,4)(14,8)(4,8) for redundancy interaction.
Gates: G-A anchors; G-J1 shr(4131,H4IN)>=0.30 & shr(4131,R4IN)<0.15;
G-J2 shr(7361,H14)>=0.30 & shr(7361,H25)<0.15; G-J3 descriptive.
Head lists frozen per prereg (do not edit).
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
from p3988_d25_gain3_head_relation import core4                # noqa: E402

OUT = Path('tests/gpt5/result/p3991_d26_pathway')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = '09468e6b54d66d5f'
AMP_LAYER = 37
HH_LAYER = 38
KO_LAYER = 4
HEAD_DIM = 128
H4IN = [30, 1, 19, 11]
H14 = [14]
H25 = [25]
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
ANCH_H14_EFF = 0.0592
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(a):
    return [np.asarray(x) for x in a]


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    res = dict(mode='smoke' if smoke else 'main', n_mat=len(neutral),
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_p = sha256('research/glm5/docs/P3991_D26_PATHWAY_PREREG_v1.md')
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
        top16g = [int(x) for x in eo[:16]]
        assert int(eo[0]) == 8833
        enc = [gm.tok.encode(s, add_special_tokens=False)
               for s in neutral]
        gnat = pos0_states3(gm, enc, len(gm.layers))
        gko = pos0_states3(gm, enc, len(gm.layers), ko_layer=KO_LAYER,
                           ko_idx=top16g)
        off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
        mi = -off36
        res['inj_norm'] = round(
            float(np.linalg.norm(mi, axis=1).mean()), 1)
        # deterministic R4IN rule: 4 smallest wg head-block norms of
        # #4131, excluding H4IN
        with gm.block(HH_LAYER) as layer:
            W = layer.mlp.gate_up_proj.weight.detach().float() \
                .cpu().numpy()
        inter = W.shape[0] // 2
        wg = W[4131]
        bnorm = np.linalg.norm(wg.reshape(32, HEAD_DIM), axis=1)
        cand = [h for h in np.argsort(bnorm) if int(h) not in H4IN]
        R4IN = [int(h) for h in cand[:4]]
        res['R4IN'] = R4IN
        print(f'R4IN={R4IN} (rule: 4 smallest wg head-blocks of 4131, '
              f'excl {H4IN})', flush=True)
        # ---------- loss arms ----------
        arms = [
            ('NAT', None, None, None),
            ('KO16', top16g, None, None),
            ('ZERO', top16g, rows(0 * mi), None),
            ('MI@1', top16g, rows(1.0 * mi), None),
            ('H14_MI', top16g, rows(1.0 * mi), H14),
            ('H4IN_MI', top16g, rows(1.0 * mi), H4IN),
            ('R4IN_MI', top16g, rows(1.0 * mi), R4IN),
            ('P14_4_MI', top16g, rows(1.0 * mi), [14, 4]),
            ('P14_8_MI', top16g, rows(1.0 * mi), [14, 8]),
            ('P4_8_MI', top16g, rows(1.0 * mi), [4, 8]),
        ]
        for name, kidx, orows, hc in arms:
            loss = core4(gm, neutral, KO_LAYER, kidx, 36, orows,
                         head_cut=(AMP_LAYER, hc) if hc else None)
            res[name] = loss
            print(f'A {name}: loss={loss:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat0 = res['NAT']
        res['d'] = {a: round(res[a] - nat0, 4) for a, *_ in arms}
        mir = res['d']['MI@1']
        res['eff'] = {a: round(res['d'][a] - mir, 4)
                      for a in ('H14_MI', 'H4IN_MI', 'R4IN_MI',
                                'P14_4_MI', 'P14_8_MI', 'P4_8_MI')}
        # ---------- captures ----------
        caps = {}
        for name, hc in [('MI', None), ('H4IN', H4IN), ('R4IN', R4IN),
                         ('H14', H14), ('H25', H25)]:
            caps[name] = core4(gm, neutral, KO_LAYER, top16g, 36,
                               rows(1.0 * mi), capture=True,
                               head_cut=(AMP_LAYER, hc) if hc else None)
            print(f'C {name} done ({time.time() - T0:.0f}s)', flush=True)
        hh_nat = core4(gm, neutral, KO_LAYER, None, 36, None,
                       capture=True)
        diff = {k: caps[k] - hh_nat for k in caps}
        res['dhh_norm'] = {
            k: {'4131': round(float(np.linalg.norm(diff[k][:, 4131])), 1),
                '7361': round(float(np.linalg.norm(diff[k][:, 7361])), 1)}
            for k in caps}

        def shr(k, s):
            ks = str(k)
            base = res['dhh_norm']['MI'][ks]
            return (round(1 - res['dhh_norm'][s][ks] / base, 4)
                    if base > 1e-9 else None)

        res['shr'] = {'4131': {'H4IN': shr(4131, 'H4IN'),
                               'R4IN': shr(4131, 'R4IN')},
                      '7361': {'H14': shr(7361, 'H14'),
                               'H25': shr(7361, 'H25')}}
        print(f"captures done ({time.time() - T0:.0f}s)", flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    # ---------- verdicts ----------
    fails = res['fails'] = []
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    if not smoke:
        res['anchor'] = dict(
            ok=(abs(res['d']['KO16'] - ANCH_KO) <= 0.02
                and abs(res['d']['MI@1'] - ANCH_MIR) <= 0.15
                and abs(res['d']['ZERO'] - res['d']['KO16']) <= 0.02
                and abs(res['eff']['H14_MI'] - ANCH_H14_EFF) <= 0.02))
        if not res['anchor']['ok']:
            fails.append('G-A')
        s1 = res['shr']['4131']
        res['g_j1'] = dict(shr_h4in=s1['H4IN'], shr_r4in=s1['R4IN'],
                           ok=bool(s1['H4IN'] is not None
                                   and s1['H4IN'] >= 0.30
                                   and s1['R4IN'] is not None
                                   and s1['R4IN'] < 0.15))
        if not res['g_j1']['ok']:
            fails.append('G-J1')
        s2 = res['shr']['7361']
        res['g_j2'] = dict(shr_h14=s2['H14'], shr_h25=s2['H25'],
                           ok=bool(s2['H14'] is not None
                                   and s2['H14'] >= 0.30
                                   and s2['H25'] is not None
                                   and s2['H25'] < 0.15))
        if not res['g_j2']['ok']:
            fails.append('G-J2')
        # descriptive pair interactions (singles 4/8 from 3987 report;
        # 14 from this run's own H14_MI for run-consistency)
        res['interact'] = {'14_4': None, '14_8': None, '4_8': None}
        f87 = Path('tests/gpt5/result/p3987_d24_head_localize/'
                   'report.json')
        if f87.exists():
            e87 = json.loads(f87.read_text(encoding='utf-8'))[
                'head_effect_MI']
            e4 = e87.get('4')
            e8 = e87.get('8')
            if e4 is not None and e8 is not None:
                res['interact'] = {
                    '14_4': round(res['eff']['P14_4_MI']
                                  - res['eff']['H14_MI'] - e4, 4),
                    '14_8': round(res['eff']['P14_8_MI']
                                  - res['eff']['H14_MI'] - e8, 4),
                    '4_8': round(res['eff']['P4_8_MI'] - e4 - e8, 4)}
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
    # block-norm rule: smallest 4 excluding given set
    bnorm = np.array([5.0, 0.1, 0.2, 3.0, 0.3, 0.4, 9.0])
    excl = {0, 6}
    cand = [h for h in np.argsort(bnorm) if int(h) not in excl]
    got = [int(h) for h in cand[:4]]
    assert got == [1, 2, 4, 5], f'rule mismatch: {got}'
    # shrink arithmetic
    base, cut = 100.0, 40.0
    assert abs((1 - cut / base) - 0.6) < 1e-9
    # interaction arithmetic
    pair, s_a, s_b = 0.10, 0.06, 0.06
    assert abs((pair - s_a - s_b) - (-0.02)) < 1e-9
    assert H4IN == [30, 1, 19, 11] and H14 == [14] and H25 == [25]
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
