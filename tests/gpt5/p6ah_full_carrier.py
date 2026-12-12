# -*- coding: utf-8 -*-
"""P6ah (3946): FULL mega-mode carrier hunt. In the FULL long-sentence
field #8833 is nearly off (HH ~0.002 vs ISO 544, P6ag) yet the mega-mode
persists (norm ~429/331). Who carries it there? Port the P6af/P6ag
energy-gradient KO protocol to FULL material: R0 direction sanity,
R1 energy concentration (diagnostic ordering), R2 KO ladder (top-K vs
random vs HH-matched), R3 single-neuron gradient on top-16 (+ #8833 as
negative control), R4 class geometry under best KO, R5 overlap with the
P6ae recovery subnet.
Prereg: research/glm5/docs/P6AH_FULL_CARRIER_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6ad_commonmode as p6ad                                   # noqa: E402
import p6ae_recovery_neurons as p6ae                             # noqa: E402
import p6af_megamode_identity as p6af                            # noqa: E402
import p6ag_neuron8833 as p6ag                                   # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
import p6h_seed_replication as p6hB                              # noqa: E402

OUT = Path('tests/gpt5/result/p6ah_full_carrier')
L4 = 4
K_LADDER = (16, 64, 256)
K_OVER = 256                     # R5 overlap set size
SEEDS = (11, 12, 13)
N8833 = None                     # set in main
D_ETA = 0.01
D_ACC = 0.10                     # 4 rows/class -> relaxed gate (prereg)
VOCABS = (('A', p6cA), ('B', p6hB))


# ---------------------------------------------------------------- verdicts
def verdict_ko(pos_ratios, rand_ratios):
    """R2 ladder: any pos arm collapsing while all random arms stay up."""
    pmin = min(pos_ratios)
    rmin = min(rand_ratios)
    if pmin <= 0.5 and rmin >= 0.9:
        return 'CARRIER-CONCENTRATED', round(pmin, 3), round(rmin, 3)
    if pmin < rmin - 0.1:
        return 'PARTIAL-CARRIER', round(pmin, 3), round(rmin, 3)
    return 'DISPERSED', round(pmin, 3), round(rmin, 3)


def verdict_single(ratios_by_neuron, r8833):
    """R3: top-16 single-neuron KO gradient; #8833 = negative control."""
    vals = [v for n, v in ratios_by_neuron if n != N8833]
    mn = min(vals)
    if mn < 0.6 and r8833 > 0.9:
        return 'SINGLE-CARRIER-EXISTS', round(mn, 3)
    if mn > 0.8 and r8833 > 0.9:
        return 'NO-SINGLE-CARRIER', round(mn, 3)
    return 'PARTIAL-GRADIENT', round(mn, 3)


def verdict_geom(d_eta, d_acc):
    if d_eta < D_ETA and d_acc < D_ACC:
        return 'SPARED'
    return 'DEPENDENT'


def verdict_over(J, J0):
    r = J / max(J0, 1e-9)
    if r >= 10:
        return 'SAME-SET', round(r, 2)
    if r <= 1.0 / 3.0:
        return 'DISTINCT-SETS', round(r, 2)
    return 'PARTIAL-OVERLAP', round(r, 2)


# ---------------------------------------------------------------- capture
def capture_full(model, mat, ko_map=None):
    caps, _ = p6x.forward_cap(model, mat['prompts'], mat['spans'],
                              mat['labels'], [L4], ko_map=ko_map,
                              need_full=True)
    p6x.gate_check(caps, [], [(L4, 'MD')])
    return (caps[(L4, 'MD')].astype(np.float64),
            caps[(L4, 'HH')].astype(np.float64))


def ko_arm(model, mat, name, km, D_nat, m_nat_n, m_iso_n, nat_norm):
    Dk, _ = capture_full(model, mat, ko_map={L4: km})
    mk = Dk.mean(0)
    nk = float(np.mean(np.linalg.norm(Dk, axis=1)))
    ratio = nk / max(nat_norm, 1e-12)
    dcos_full = float(abs(mk @ m_nat_n) / max(np.linalg.norm(mk), 1e-12))
    dcos_iso = float(abs(mk @ m_iso_n) / max(np.linalg.norm(mk), 1e-12))
    dk = p6ad.decompose(Dk.astype(np.float32))
    out = dict(ratio=round(ratio, 4), dir_cos=round(dcos_full, 4),
               dir_cos_iso=round(dcos_iso, 4), cm=round(dk['cm'], 4))
    print(f'  KO {name}: ratio={ratio:.3f} dcos={dcos_full:.3f} '
          f'dcos_iso={dcos_iso:.3f} cm={dk["cm"]:.3f}', flush=True)
    return out, Dk


# ---------------------------------------------------------------- main
def main(smoke=False):
    global N8833
    N8833 = p6ag.load_n8833()
    ladder = (64,) if smoke else K_LADDER
    n_rand = 2 if smoke else 3
    top_single = 8 if smoke else 16
    OUT.mkdir(parents=True, exist_ok=True)
    model = Engine()
    res = dict(phase=3946, smoke=smoke, n8833=N8833, prereg=
               'research/glm5/docs/P6AH_FULL_CARRIER_PREREG_v1.md',
               cells={})
    try:
        cells = VOCABS[:1] if smoke else VOCABS
        for tag, mod in cells:
            print(f'==== vocab {tag}', flush=True)
            mat = p6x.true_material(mod, model, smoke)
            # ---- ISO reference direction (P6af protocol)
            esp_iso = [list(range(len(model.tok.encode(
                p, add_special_tokens=False)))) for p in mat['iso']]
            caps_iso, _ = p6x.forward_cap(model, mat['iso'], esp_iso,
                                          mat['ilabels'], [L4],
                                          need_full=True)
            m_iso = caps_iso[(L4, 'MD')].astype(np.float64).mean(0)
            m_iso_n = m_iso / max(np.linalg.norm(m_iso), 1e-12)
            # ---- natural FULL capture
            D_nat, HH_nat = capture_full(model, mat)
            m_nat = D_nat.mean(0)
            m_nat_n = m_nat / max(np.linalg.norm(m_nat), 1e-12)
            nat_norm = float(np.mean(np.linalg.norm(D_nat, axis=1)))
            dec = p6ad.decompose(D_nat.astype(np.float32))
            hh_mean = HH_nat.mean(0)
            r0 = dict(
                dir_cos_iso=round(float(abs(m_nat @ m_iso_n)), 4),
                norm=round(nat_norm, 2),
                cm=round(dec['cm'], 4),
                eff_rank=round(dec['eff_rank'], 3),
                hh8833=round(float(hh_mean[N8833]), 6),
                n_rows=len(mat['prompts']), n_cls=len(set(mat['labels'])))
            print(f'  R0: {r0}', flush=True)
            with model.block(L4) as layer:
                W = layer.mlp.down_proj.weight.detach().float(
                    ).cpu().numpy().astype(np.float64)
            H = W.shape[1]
            # ---- R1 energy concentration (diagnostic ordering)
            conc, e_order = p6af.energy_share(hh_mean, m_nat, W,
                                              k_list=(1, 5, 16, 64, 256))
            print(f'  R1: top1={conc["top1"]} top16={conc["top16"]} '
                  f'top256={conc["top256"]}', flush=True)
            # ---- R5 recovery subnet (FULL contributions)
            contrib_g, _, _ = p6ae.class_contrib(model, mat,
                                                 p6x.ATTR_BLOCKS)
            rec = set(np.argsort(contrib_g[L4])[-K_OVER:].tolist())
            e_top = set(int(x) for x in e_order[:K_OVER])
            J = float(len(rec & e_top) / max(len(rec | e_top), 1))
            rngJ = np.random.default_rng(SEEDS[0] + 5)
            js = []
            for _ in range(200):
                s1 = rngJ.choice(H, K_OVER, replace=False)
                s2 = rngJ.choice(H, K_OVER, replace=False)
                js.append(len(set(s1.tolist()) & set(s2.tolist())) /
                          len(set(s1.tolist()) | set(s2.tolist())))
            J0 = float(np.mean(js))
            v_over, ov_r = verdict_over(J, J0)
            print(f'  R5: J={J:.4f} J0={J0:.4f} -> {v_over}', flush=True)
            # ---- R2 KO ladder
            bins = p6af.hh_bins(hh_mean)
            arms = {}
            pos_ratios, rand_ratios = [], []
            best_arm, best_Dk, best_ratio = None, None, 2.0
            for K in ladder:
                pos = [int(x) for x in e_order[:K]]
                name = f'pos{K}'
                out, Dk = ko_arm(model, mat, name, pos, D_nat,
                                 m_nat_n, m_iso_n, nat_norm)
                arms[name] = out
                pos_ratios.append(out['ratio'])
                if out['ratio'] < best_ratio:
                    best_arm, best_Dk, best_ratio = name, Dk, out['ratio']
                rsets = p6af.rand_sets(H, K, n_rand, SEEDS[0] + K)
                msets = [p6af.hh_matched_set(hh_mean, bins, pos, s)
                         for s in range(n_rand)]
                for s, (rs, ms) in enumerate(zip(rsets, msets)):
                    for kind, st in (('rnd', rs), ('mat', ms)):
                        out, _ = ko_arm(
                            model, mat, f'{kind}{K}_s{s}', st, D_nat,
                            m_nat_n, m_iso_n, nat_norm)
                        arms[f'{kind}{K}_s{s}'] = out
                        if kind == 'rnd':
                            rand_ratios.append(out['ratio'])
            v_ko, pmin, rmin = verdict_ko(pos_ratios, rand_ratios)
            print(f'  R2: {v_ko} (pmin={pmin} rmin={rmin})', flush=True)
            # ---- R3 single-neuron gradient (top-16 + #8833 control)
            single = {}
            for j in e_order[:top_single]:
                out, _ = ko_arm(model, mat, f'single{int(j)}', [int(j)],
                                D_nat, m_nat_n, m_iso_n, nat_norm)
                single[int(j)] = out['ratio']
            out8833, _ = ko_arm(model, mat, 'single8833', [N8833],
                                D_nat, m_nat_n, m_iso_n, nat_norm)
            single[N8833] = out8833['ratio']
            v_single, smin = verdict_single(sorted(single.items()),
                                            single[N8833])
            print(f'  R3: {v_single} (min={smin}, n8833='
                  f'{single[N8833]:.3f})', flush=True)
            # ---- R4 geometry under best KO
            e2_nat = p6ag.eta2(D_nat, mat['labels'])
            acc_nat = p6ag.nc_acc(D_nat, mat['labels'])
            e2_ko = p6ag.eta2(best_Dk, mat['labels'])
            acc_ko = p6ag.nc_acc(best_Dk, mat['labels'])
            d_eta = abs(e2_ko - e2_nat)
            d_acc = abs(acc_ko - acc_nat)
            v_geom = verdict_geom(d_eta, d_acc)
            geom = dict(arm=best_arm, eta2_nat=round(e2_nat, 4),
                        eta2_ko=round(e2_ko, 4),
                        acc_nat=round(acc_nat, 4), acc_ko=round(acc_ko, 4),
                        d_eta=round(d_eta, 4), d_acc=round(d_acc, 4),
                        verdict=v_geom)
            print(f'  R4: {geom}', flush=True)
            res['cells'][tag] = dict(
                R0=r0, R1=conc, R2=dict(verdict=v_ko, pmin=pmin,
                                        rmin=rmin, arms=arms),
                R3=dict(verdict=v_single, min=smin,
                        n8833_ratio=single[N8833], ratios=single),
                R4=geom,
                R5=dict(J=round(J, 4), J0=round(J0, 4), ratio=ov_r,
                        verdict=v_over))
        # ---- verdicts
        vs = {t: dict(R2=c['R2']['verdict'], R3=c['R3']['verdict'],
                      R4=c['R4']['verdict'], R5=c['R5']['verdict'])
              for t, c in res['cells'].items()}
        res['verdicts'] = vs
        consistent = len({(v['R2'], v['R3'], v['R4'], v['R5'])
                          for v in vs.values()}) == 1
        res['consistent'] = consistent
        print('VERDICTS', json.dumps(vs, ensure_ascii=False),
              'consistent' if consistent else 'INCONSISTENT', flush=True)
        (OUT / ('smoke_report.json' if smoke else 'report.json')
         ).write_text(json.dumps(res, indent=1), encoding='utf-8')
        print('report written', flush=True)
    finally:
        model.close()


def selftest():
    # verdict_ko
    assert verdict_ko([0.4, 0.6], [0.95, 1.0])[0] == 'CARRIER-CONCENTRATED'
    assert verdict_ko([0.7, 0.8], [0.95, 1.0])[0] == 'PARTIAL-CARRIER'
    assert verdict_ko([0.9, 0.95], [0.93, 1.0])[0] == 'DISPERSED'
    assert verdict_ko([0.4], [0.7])[0] == 'PARTIAL-CARRIER'
    # verdict_single
    N8833 = 8833
    globals()['N8833'] = 8833
    v = verdict_single([(8833, 0.95), (10, 0.5), (11, 0.9)], 0.95)
    assert v[0] == 'SINGLE-CARRIER-EXISTS', v
    v = verdict_single([(8833, 0.95), (10, 0.9), (11, 0.95)], 0.95)
    assert v[0] == 'NO-SINGLE-CARRIER', v
    v = verdict_single([(8833, 0.5), (10, 0.9)], 0.5)
    assert v[0] == 'PARTIAL-GRADIENT', v
    # verdict_geom
    assert verdict_geom(0.005, 0.03) == 'SPARED'
    assert verdict_geom(0.02, 0.03) == 'DEPENDENT'
    assert verdict_geom(0.005, 0.15) == 'DEPENDENT'
    # verdict_over
    assert verdict_over(0.2, 0.01)[0] == 'SAME-SET'
    assert verdict_over(0.002, 0.01)[0] == 'DISTINCT-SETS'
    assert verdict_over(0.08, 0.2)[0] == 'PARTIAL-OVERLAP'
    # energy share sanity (p6af.energy_share)
    rng = np.random.default_rng(0)
    hh = rng.random(32) * np.array([10] + [1] * 31)
    m = rng.standard_normal(8)
    W = rng.standard_normal((8, 32))
    conc, order = p6af.energy_share(hh, m, W, k_list=(1, 5, 16))
    assert conc['top1'] <= conc['top5'] <= conc['top16']
    # matched-set control: same-size, distinct bins per member
    bins = p6af.hh_bins(hh)
    s = p6af.hh_matched_set(hh, bins, [0, 1, 2], 3)
    assert len(s) >= 1
    # eta2 / nc_acc helpers exist and run on synthetic data
    X = np.stack([rng.standard_normal(4) + np.eye(4)[y] * 3
                  for y in [0, 0, 1, 1, 2, 2, 3, 3]])
    y = [0, 0, 1, 1, 2, 2, 3, 3]
    e = p6ag.eta2(X, y)
    assert 0.0 <= e <= 1.0, e
    a = p6ag.nc_acc(X, y)
    assert a > 0.5, a
    print('selftest OK', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
