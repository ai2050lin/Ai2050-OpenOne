# P4387 — GEMMA PUSH-THEN-DELTA（预测② 顺序实验，GPU 极小 ~20s）
# PREREG v1 冻结 2026-12-16 23:28, sha256 df554b2d...a3cbd91
# 「先推后叠」≡ 读出态级共现竞争：外加均匀方向端点 vs 注入内容身份。
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import p4319_m2_xmaterial as P19  # noqa: E402
import p4314_m2_subspace_race as P14  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4387_push_delta')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P74_RES = os.path.join(HERE, 'result', 'p4374_wrongdonor_ctrl')
P80_RES = os.path.join(HERE, 'result', 'p4380_pure_endpoint')

G_MAIN = 0.60
GAMMA_MAIN = 8.0
GAMMA_CHECK = 4.0
D0MED_REF = {'qwen': 733.93, 'gemma': 12283.86}
# (push_axis, endpoint_of_plus, endpoint_of_minus) — P4380 report endpoint 表
PUSH_CFG = {'gemma': (1, 1, 0), 'qwen': (0, 2, 1)}
ANCH_BIT_TOL = 0.0
T0 = time.time()

PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4387_PREREG_v1.md'), 'rb').read()).hexdigest()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def selftest():
    assert G_MAIN == 0.60 and GAMMA_MAIN == 8.0 and GAMMA_CHECK == 4.0
    assert PUSH_CFG['gemma'][0] == 1
    # trap-1: dirwin/conwin toy with ambiguity mask (hand value)
    am = np.array([1, 0, 2, 1])
    dc = np.array([2, 2, 2, 1])
    endp = 1
    valid = np.array([True, True, True, False])
    amb = dc == endp
    dirwin = ((am == endp) & ~amb & valid).sum() / (~amb & valid).sum()
    conwin = ((am == dc) & ~amb & valid).sum() / (~amb & valid).sum()
    # non-ambig valid rows: 0,1,2 -> am vs endp: T,F,F ; am vs dc: F,F,T
    assert abs(dirwin - 1 / 3) < 1e-12 and abs(conwin - 1 / 3) < 1e-12
    # trap-2: push formula linearity toy
    Hr = np.array([[1.0, 0.0]])
    w = np.array([0.0, 1.0])
    Hp = Hr + 2.0 * 3.0 * w
    assert np.allclose(Hp, [[1.0, 6.0]])
    # trap-3: exclusion of ambiguous rows from gate denominator
    assert (~amb & valid).sum() == 3 and amb.sum() == 1
    # trap-4: endpoint mapping frozen refs (P4380 report endpoint 表)
    assert PUSH_CFG['gemma'] == (1, 1, 0) and PUSH_CFG['qwen'] == (0, 2, 1)
    log('selftest PASS')


def load_core(model):
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    kd = raw40['kd'].astype(np.int64)
    z74 = np.load(os.path.join(P74_RES, f'raw_{model}.npz'))
    wrong = z74['wrong'].astype(np.int64)
    assert (kd[wrong] != kd).all()
    nl = P19.LAYERS_BY_MODEL[model]
    U_src, _ = P19.source_subspaces(model, nl - 1)
    lam_all, D_all, Hr_all = {}, {}, {}
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        D = z['Hd'].astype(np.float64) - Hr
        z0 = np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
        D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
        d0 = np.linalg.norm(D0 @ U_src.T, axis=1)
        ds = np.linalg.norm(D @ U_src.T, axis=1)
        lam_all[si] = np.where(ds > 1e-8, d0 / np.maximum(ds, 1e-8), 1.0)
        D_all[si] = D
        Hr_all[si] = Hr
    valid = {}
    for si in range(1, 5):
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        valid[si] = np.argmax(base.astype(np.float64), axis=1) == ks
    return ks, kd, wrong, z74, U_src, lam_all, D_all, Hr_all, valid


def main(model):
    os.makedirs(RES, exist_ok=True)
    np.random.seed(4387)
    ks, kd, wrong, z74, U_src, lam_all, D_all, Hr_all, valid = \
        load_core(model)
    dc = kd[wrong]
    PUSH_AX, endp_p, endp_m = PUSH_CFG[model]
    w = U_src[PUSH_AX]
    axname = f'ax{PUSH_AX}'
    tok_ids = [P14.CLS_TOKEN1[model][w2] for w2 in P19.CLS_WORDS]
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    raw_store = {}
    norm_tab = []
    for si in range(1, 5):
        Hr = Hr_all[si]
        D = D_all[si]
        lam = lam_all[si]
        Dw = lam[:, None] * D[wrong]

        def run(tag, Hp):
            lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
            raw_store[f'{si}:{tag}_am'] = np.argmax(lg, axis=1).astype(np.int8)
            raw_store[f'{si}:{tag}_logits'] = lg.astype(np.float32)
            return lg

        for g, gtag in ((GAMMA_MAIN, 'g8'), (GAMMA_CHECK, 'g4')):
            run(f'pushP_{gtag}', Hr + g * D0MED_REF[model] * w[None, :])
            run(f'pushM_{gtag}', Hr - g * D0MED_REF[model] * w[None, :])
            run(f'sumP_{gtag}', Hr + g * D0MED_REF[model] * w[None, :] + Dw)
            run(f'sumM_{gtag}', Hr - g * D0MED_REF[model] * w[None, :] + Dw)
            norm_tab.append(dict(
                step=si, gamma=g,
                push_norm=float(g * D0MED_REF[model]),
                delta_norm_med=float(np.median(np.linalg.norm(Dw, axis=1))),
                delta_norm_q25=float(np.quantile(
                    np.linalg.norm(Dw, axis=1), 0.25)),
                delta_norm_q75=float(np.quantile(
                    np.linalg.norm(Dw, axis=1), 0.75))))
        run('delta_only', Hr + Dw)
        log(f'step {si} arms done')
    m.close()

    # ---- anchors (before verdict; gemma primary) ----
    a1_dev, a2_dev = 0.0, 0.0
    z80 = np.load(os.path.join(P80_RES, f'raw_{model}.npz'))
    for si in range(1, 5):
        for sname in ('+', '-'):
            b = raw_store[f'{si}:pushP_g8_am' if sname == '+' else
                          f'{si}:pushM_g8_am'].astype(np.int64)
            ref = z80[f'{si}:{axname}{sname}_g8_am'].astype(np.int64)
            a1_dev = max(a1_dev, float((b[valid[si]] != ref[valid[si]])
                                       .mean()))
        b = raw_store[f'{si}:delta_only_am'].astype(np.int64)
        ref = z74[f'{si}:wrong_c1_am'].astype(np.int64)
        a2_dev = max(a2_dev, float((b[valid[si]] != ref[valid[si]]).mean()))
    z0 = np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
    D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
    d0_med = float(np.median(np.linalg.norm(D0 @ U_src.T, axis=1)))
    a3 = abs(d0_med - D0MED_REF[model]) / D0MED_REF[model]
    assert a1_dev <= ANCH_BIT_TOL, f'A1 push anchor dev={a1_dev}'
    assert a2_dev <= ANCH_BIT_TOL, f'A2 delta anchor dev={a2_dev}'
    assert a3 < 0.01, f'A3 d0med rel dev={a3}'

    # ---- gates (gamma=8 primary) ----
    vpool = np.concatenate([valid[si] for si in range(1, 5)])
    dc4 = np.tile(dc, 4)

    def gate(tag, endp):
        am = np.concatenate([raw_store[f'{si}:{tag}_am'].astype(np.int64)
                             for si in range(1, 5)])
        amb = np.tile(dc == endp, 4)
        keep = vpool & ~amb
        dirwin = float((am[keep] == endp).mean())
        conwin = float((am[keep] == dc4[keep]).mean())
        purity = float((am[vpool] == endp).mean())
        return dict(tag=tag, n_keep=int(keep.sum()), dirwin=round(dirwin, 4),
                    conwin=round(conwin, 4),
                    purity_all=round(purity, 4), n_amb=int(amb.sum()))

    gates = {}
    gp = gate('sumP_g8', endp_p)
    gm = gate('sumM_g8', endp_m)
    g4p = gate('sumP_g4', endp_p)
    g4m = gate('sumM_g4', endp_m)

    def verdict_of(g):
        if g['dirwin'] >= G_MAIN:
            return 'DIRECTION_DOMINATES'
        if g['conwin'] >= G_MAIN:
            return 'CONTENT_DOMINATES'
        return 'CONTESTED_MIXED'

    vp, vm = verdict_of(gp), verdict_of(gm)
    if vp == vm:
        verdict = vp
    else:
        verdict = f'SIGN_SPLIT_{vp}_VS_{vm}'
    stable = (verdict_of(g4p) == vp) and (verdict_of(g4m) == vm)
    push_pur = dict(
        pushP_g8=gate('pushP_g8', endp_p),
        pushM_g8=gate('pushM_g8', endp_m),
        delta_only=None)
    do = np.concatenate([raw_store[f'{si}:delta_only_am'].astype(np.int64)
                         for si in range(1, 5)])
    push_pur['delta_only'] = dict(
        donor_hit=round(float((do[vpool] == dc4[vpool]).mean()), 4))

    steps_tab = []
    for si in range(1, 5):
        row = dict(step=si, n=int(valid[si].sum()))
        for tag in ('pushP_g8', 'pushM_g8', 'sumP_g8', 'sumM_g8',
                    'sumP_g4', 'sumM_g4', 'delta_only'):
            am = raw_store[f'{si}:{tag}_am'].astype(np.int64)
            endp = endp_p if 'P' in tag.split('_')[0] else endp_m
            row[f'{tag}_endp'] = round(float(
                (am[valid[si]] == endp).mean()), 4)
            row[f'{tag}_dc'] = round(float(
                (am[valid[si]] == dc[valid[si]]).mean()), 4)
        steps_tab.append(row)
    amP_all = np.concatenate([raw_store[f'{si}:sumP_g8_am'].astype(np.int64)
                              for si in range(1, 5)])
    amM_all = np.concatenate([raw_store[f'{si}:sumM_g8_am'].astype(np.int64)
                              for si in range(1, 5)])
    dc_tab = {}
    for dval in sorted(set(dc.tolist())):
        mm = vpool & (dc4 == dval)
        dc_tab[f'dc{dval}'] = dict(
            n=int(mm.sum()),
            sumP_endp=round(float((amP_all[mm] == endp_p).mean()), 4),
            sumM_endp=round(float((amM_all[mm] == endp_m).mean()), 4))

    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        ks=ks, kd=kd, wrong=wrong, dc=dc,
                        prereg_sha=PREREG_SHA, **raw_store)
    report = dict(
        prereg_sha=PREREG_SHA, model=model, verdict=verdict,
        g4_stable=bool(stable),
        gate=dict(constants=dict(G_MAIN=G_MAIN, GAMMA_MAIN=GAMMA_MAIN,
                                 GAMMA_CHECK=GAMMA_CHECK,
                                 PUSH_AX=PUSH_AX, D0MED_REF=D0MED_REF[model]),
                  sumP_g8=gp, sumM_g8=gm, sumP_g4=g4p, sumM_g4=g4m,
                  single_arms=push_pur, dc_table=dc_tab),
        anchors=dict(A1_push_bitdev=a1_dev, A2_delta_bitdev=a2_dev,
                     A3_d0med_reldev=round(a3, 6)),
        norm_table=norm_tab, steps_table=steps_tab)
    json.dump(report, open(os.path.join(
        RES, f'report_{model}.json'), 'w', encoding='utf-8'),
        ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {verdict} g4_stable={stable}')
    log('sumP_g8 ' + json.dumps(gp) + ' sumM_g8 ' + json.dumps(gm))
    log('steps: ' + json.dumps(steps_tab))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    ap.add_argument('--model', choices=['gemma', 'qwen'], default='gemma')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        ks, kd, wrong, z74, U_src, lam_all, D_all, Hr_all, valid = \
            load_core(a.model)
        assert U_src.shape[0] == 3 and (lam_all[1] > 0).all()
        w = U_src[PUSH_CFG[a.model][0]]
        Hp = Hr_all[1][:4] + 8.0 * D0MED_REF[a.model] * w[None, :]
        assert np.isfinite(Hp).all()
        print('SMOKE PASS', Hp.shape)
    else:
        main(a.model)
