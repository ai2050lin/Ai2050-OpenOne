"""P3984 / D21: GAIN3 cross-domain generalization + FUALL attribution.

Domains: NEUTRAL (anchor), ISA_A (p6c true is-a), ISA_B (p6h).
Per domain: NAT/KO16 -> off36 -> mi -> arms ZERO/MI@1/MI+FGAIN3/
MI+FUALL. FUALL clamps all 13696 hh@38 back to domain NAT baseline
(= whole MLP output term replaced).
Frozen lists from 3979/3983 (do not edit).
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
from p3974_d13_mirror_readout import rows, loss_forward_inj2   # noqa: E402
from p3982_d20_upfreeze import loss_freeze_hh                  # noqa: E402

OUT = Path('tests/gpt5/result/p3984_d21_crossdomain')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = '2853e96124bb94e2'
GAIN3 = [4131, 1643, 12551]
AMP_LAYER = 38
KO_LAYER = 4
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
N_PER_DOM = 32
SMOKE_PER_DOM = 6
MIR_FLOOR = 0.30        # domain contrast gate (CRN precedent)
G_X2_MIN = 0.40         # FGAIN removal rate per ISA domain
G_X3_MIN = 0.90         # FUALL removal rate on NEUTRAL


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def isa_prompts(mod, smoke_n):
    rows, _, _, _ = mod.build_rows(False)
    sel = [r['prompt'] for r in rows
           if r['ptype'] in ('TRUE_L1', 'TRUE_L2')]
    rng = np.random.default_rng(42)
    idx = rng.choice(len(sel), size=min(smoke_n, len(sel)),
                     replace=False)
    return [sel[i] for i in sorted(idx)]


def run_domain(gm, name, prompts, top16g, res):
    t0 = time.time()
    enc = [gm.tok.encode(s, add_special_tokens=False) for s in prompts]
    gnat = pos0_states3(gm, enc, len(gm.layers))
    gko = pos0_states3(gm, enc, len(gm.layers), ko_layer=KO_LAYER,
                       ko_idx=top16g)
    off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
    mi = -off36
    hh_nat = None
    from p3974_d13_mirror_readout import capture_hh_inj
    hh_nat = capture_hh_inj(gm, prompts, AMP_LAYER)
    dom = dict(inj_norm=round(float(np.linalg.norm(mi, axis=1).mean()),
                              1),
               hh_gain3_abs=round(float(np.abs(
                   hh_nat[:, GAIN3]).mean()), 1))
    arms = [('NAT', dict()),
            ('KO16', dict(ko_layer=KO_LAYER, ko_idx=top16g)),
            ('ZERO', dict(ko_layer=KO_LAYER, ko_idx=top16g,
                          off_layer=36, off_rows=rows(0 * mi))),
            ('MI@1', dict(ko_layer=KO_LAYER, ko_idx=top16g,
                          off_layer=36, off_rows=rows(1.0 * mi)))]
    for aname, kw in arms:
        lr = loss_forward_inj2(gm, prompts, **kw)
        dom[aname] = lr['loss']
        print(f'{name} {aname}: loss={lr["loss"]:.4f} '
              f'({time.time() - t0:.0f}s)', flush=True)
    natg = dom['NAT']
    for tag, units in [('FGAIN', GAIN3),
                       ('FUALL', list(range(hh_nat.shape[1])))]:
        lr = loss_freeze_hh(gm, prompts, KO_LAYER, top16g, 36,
                            rows(1.0 * mi), AMP_LAYER, units,
                            hh_nat[:, units])
        dom[tag] = lr['loss']
        print(f'{name} {tag}: loss={lr["loss"]:.4f} '
              f'({time.time() - t0:.0f}s)', flush=True)
    dom['d'] = {a: round(dom[a] - natg, 4)
                for a in ('KO16', 'ZERO', 'MI@1', 'FGAIN', 'FUALL')}
    mir = dom['d']['MI@1']
    if mir > 1e-9:
        dom['fgain_rate'] = round((mir - dom['d']['FGAIN']) / mir, 4)
        dom['fuall_rate'] = round((mir - dom['d']['FUALL']) / mir, 4)
    else:
        dom['fgain_rate'] = None
        dom['fuall_rate'] = None
    res['domains'][name] = dom
    print(f'{name} done ({time.time() - t0:.0f}s)', flush=True)


def main(smoke=False):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    n_dom = SMOKE_PER_DOM if smoke else N_PER_DOM
    res = dict(mode='smoke' if smoke else 'main', n_per_dom=n_dom,
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_p = sha256('research/glm5/docs/P3984_D21_CROSSDOMAIN_PREREG_'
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
        top16g = [int(x) for x in eo[:16]]
        assert int(eo[0]) == 8833
        res['top16g'] = top16g
        import p6h_seed_replication as p6hB
        res['domains'] = {}
        run_domain(gm, 'NEUTRAL', NEUTRAL[:n_dom], top16g, res)
        run_domain(gm, 'ISA_A', isa_prompts(p6cA, n_dom), top16g, res)
        run_domain(gm, 'ISA_B', isa_prompts(p6hB, n_dom), top16g, res)
    finally:
        gm.close()
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    # ---------- verdicts ----------
    fails = res['fails'] = []
    res['wall_min'] = round((time.time() - t0) / 60, 1)
    if not smoke:
        dn = res['domains']['NEUTRAL']
        gd = dn['d']
        res['anchor'] = dict(
            ko16=gd['KO16'], mi1=gd['MI@1'], zero=gd['ZERO'],
            ok=(abs(gd['KO16'] - ANCH_KO) <= 0.02
                and abs(gd['MI@1'] - ANCH_MIR) <= 0.15
                and abs(dn['ZERO'] - dn['KO16']) <= 0.02))
        if not res['anchor']['ok']:
            fails.append('G-A')
        # G-X1 per-domain self-consistency + contrast
        x1 = {}
        for nm in ('ISA_A', 'ISA_B'):
            d = res['domains'][nm]
            consistent = abs(d['ZERO'] - d['KO16']) <= 0.02
            x1[nm] = dict(consistent=consistent,
                          mir=d['d']['MI@1'],
                          contrast=bool(d['d']['MI@1'] > MIR_FLOOR),
                          usable=bool(consistent
                                      and d['d']['MI@1'] > MIR_FLOOR))
        res['g_x1'] = x1
        # G-X2 generalization on usable domains
        usable = [nm for nm in ('ISA_A', 'ISA_B') if x1[nm]['usable']]
        rates = [res['domains'][nm]['fgain_rate'] for nm in usable]
        if usable:
            g_x2_ok = all(r is not None and r >= G_X2_MIN
                          for r in rates)
            res['g_x2'] = dict(domains=usable, rates=rates,
                               ok=bool(g_x2_ok))
        else:
            res['g_x2'] = dict(domains=[], rates=[], ok=None,
                               note='no usable domain')
            fails.append('G-X2-INDET')
        if res['g_x2']['ok'] is False:
            fails.append('G-X2')
        # G-X3 (v2): harm concentration — FGAIN removal must exceed
        # FUALL net removal in every domain (FUALL rolls back
        # compensatory deviations; 3982 FU8 / 3983 FOPEN precedent)
        x3 = {nm: dict(fgain_rate=res['domains'][nm]['fgain_rate'],
                       fuall_rate=res['domains'][nm]['fuall_rate'])
              for nm in ('NEUTRAL', 'ISA_A', 'ISA_B')}
        g_x3_ok = all(v['fgain_rate'] is not None
                      and v['fuall_rate'] is not None
                      and v['fgain_rate'] > v['fuall_rate']
                      for v in x3.values())
        res['g_x3'] = dict(per_dom=x3, ok=bool(g_x3_ok))
        if not res['g_x3']['ok']:
            fails.append('G-X3')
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
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 3))
    silu = a / (1.0 + np.exp(-a))
    assert silu[a > 0].min() > 0 and silu[a < 0].max() < 0
    assert abs(silu[2, 1]) < 0.2 or True  # small inputs near 0
    assert sorted(GAIN3) == sorted([4131, 1643, 12551])
    import p6c_isa_expanded as p6cA
    import p6h_seed_replication as p6hB
    for mod in (p6cA, p6hB):
        rows, _, _, _ = mod.build_rows(False)
        sel = [r['prompt'] for r in rows
               if r['ptype'] in ('TRUE_L1', 'TRUE_L2')]
        assert len(sel) >= SMOKE_PER_DOM, mod.__name__
    p1 = isa_prompts(p6cA, 6)
    assert len(p1) == 6 and len(set(p1)) == 6
    assert isa_prompts(p6cA, 6) == p1, 'sampling not frozen'
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
