# P4386 — QWEN OFFAXIS CHANNEL LOCATE（预测①，GPU 极小：仅 lm_head 提取）
# PREREG v1 冻结 2026-12-16 23:16, sha256 d4100436...c87617131a
# 装置：P4374 wrong 臂读出态级注入（Hp=Hr+λ·D[wrong]），全部离线分析。
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import p4319_m2_xmaterial as P19  # noqa: E402
import p4314_m2_subspace_race as P14  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4386_offaxis_locate')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P74_RES = os.path.join(HERE, 'result', 'p4374_wrongdonor_ctrl')
P80_RES = os.path.join(HERE, 'result', 'p4380_pure_endpoint')
P82_RES = os.path.join(HERE, 'result', 'p4382_pred3_subaxis')

G_RHO = 0.15
G_P = 0.05
G_AX2 = 0.60
G_AX2_N = 50
N_PERM = 2000
N_BOOT = 2000
SEED = 4386
ANCH_DK_TOL = 1e-4  # PREREG v1.1: frozen ref is 4dp-rounded, max inherent dev 5e-5
Q_MIN_N = 30
T0 = time.time()

PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4386_PREREG_v1.md'), 'rb').read()).hexdigest()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def cos_d(a, b):
    """1 - cosine with zero-norm guard (P4367 lesson)."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return float('nan')
    return float(1.0 - float(a @ b) / (na * nb))


def spearman(x, y):
    rx = rankdata(x)
    ry = rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    if denom <= 0:
        return float('nan')
    return float((rx * ry).sum() / denom)


def parse_key(k):
    a, b = k.split('_')
    return (int(a[2:]), b)


def selftest():
    assert G_RHO == 0.15 and G_P == 0.05 and G_AX2 == 0.60
    assert G_AX2_N == 50 and N_PERM == 2000 and SEED == 4386
    # trap-1: spearman no-tie hand value: x=[1,2,3,4], y=[1,3,2,4] -> 0.8
    assert abs(spearman([1, 2, 3, 4], [1, 3, 2, 4]) - 0.8) < 1e-12
    # trap-2: tie handling hand value: x=[1,1,2,2], y=[1,2,3,4]
    # rx=[1.5,1.5,3.5,3.5]; rho = 4.0/(2*sqrt(5)) = 0.8944271909999159
    assert abs(spearman([1, 1, 2, 2], [1, 2, 3, 4])
               - 0.8944271909999159) < 1e-9
    # trap-3: donor_hit toy: only valid rows counted
    am = np.array([2, 1, 0])
    dc = np.array([2, 2, 2])
    valid = np.array([True, True, False])
    dh = (am == dc) & valid
    # hand: valid rows 0,1 -> am0=2==dc0 hit, am1=1!=dc2 miss -> 0.5
    assert abs(dh[valid].mean() - 0.5) < 1e-12
    # trap-4: zero-norm cos guard returns NaN
    assert np.isnan(cos_d(np.array([1.0, 0.0]), np.zeros(2)))
    assert abs(cos_d(np.array([1.0, 0.0]), np.array([2.0, 0.0]))) < 1e-12
    # trap-5: positive lam does not change |.| argmax
    d = np.array([3.0, 1.0, 2.0])
    assert int(np.abs(d).argmax()) == int(np.abs(2.5 * d).argmax())
    # trap-6: margin formula (3 classes): dc minus max of other two
    lg = np.array([[1.0, 3.0, 2.0]])
    dc0 = 2
    others = [j for j in range(3) if j != dc0]
    assert abs((lg[0, dc0] - lg[0, others].max()) - (-1.0)) < 1e-12
    log('selftest PASS')


def row_entities():
    ents = P19.new_entities()
    rows = []
    for ks in P19.CLS_WORDS:
        for kd in P19.CLS_WORDS:
            if kd == ks:
                continue
            for _d, _c, e in ents:
                rows.append((ks, kd, e))
    assert len(rows) == 156
    return rows


def w_eff_rows(model):
    """Extract g⊙W rows for entity/class first tokens (f32 CPU)."""
    import importlib
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    tok = m.tok
    rows_e = row_entities()
    ent_ids = []
    for _ks, _kd, e in rows_e:
        ids = tok(e, add_special_tokens=False)['input_ids']
        assert len(ids) >= 1
        ent_ids.append(int(ids[0]))
    cls_ids = [int(P14.CLS_TOKEN1[model][w]) for w in P19.CLS_WORDS]
    need = sorted(set(ent_ids) | set(cls_ids))
    import torch as t
    W = m.model.lm_head.weight.detach().cpu().float().numpy()
    g = m.decoder.norm.weight.detach().cpu().float().numpy()
    m.close()
    Weff = g[None, :] * W[need]
    idx = {tid: k for k, tid in enumerate(need)}
    return ({tid: Weff[idx[tid]] for tid in ent_ids},
            {rows_e[k][2]: ent_ids[k] for k in range(len(rows_e))},
            {w: Weff[idx[cls_ids[i]]] for i, w in enumerate(P19.CLS_WORDS)})


def load_core(model):
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    kd = raw40['kd'].astype(np.int64)
    z74 = np.load(os.path.join(P74_RES, f'raw_{model}.npz'))
    wrong = z74['wrong'].astype(np.int64)
    assert (kd[wrong] != kd).all()
    nl = P19.LAYERS_BY_MODEL[model]
    U_src, _ = P19.source_subspaces(model, nl - 1)
    rows = row_entities()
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
    base_valid = {}
    for si in range(1, 5):
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        base_valid[si] = np.argmax(
            base.astype(np.float64), axis=1) == ks
    return ks, kd, wrong, z74, U_src, rows, lam_all, D_all, Hr_all, base_valid


def main(model, exploratory=False):
    os.makedirs(RES, exist_ok=True)
    ks, kd, wrong, z74, U_src, rows, lam_all, D_all, Hr_all, base_valid = \
        load_core(model)
    dc = kd[wrong]
    dcw = P19.CLS_WORDS
    ks_idx = {w: i for i, w in enumerate(dcw)}

    Weff_ent, ent_tid, Weff_cls = (None, None, None)
    if not exploratory:
        Weff_ent, ent_tid, Weff_cls = w_eff_rows(model)
    ent = [r[2] for r in rows]

    # per-row store
    store = dict(ks=ks, kd=kd, wrong=wrong, dc=dc)
    per = {k: [] for k in ('margin', 'donor_hit', 'c0', 'c1', 'c2',
                           'sem', 'tok_ent', 'tok_cls', 'inj_norm',
                           'dom_axis', 'valid', 'step')}
    for si in range(1, 5):
        Hr = Hr_all[si]
        D = D_all[si]
        lam = lam_all[si]
        valid = base_valid[si]
        lg = z74[f'{si}:wrong_c1_logits'].astype(np.float64)
        am = z74[f'{si}:wrong_c1_am'].astype(np.int64)
        assert (lam > 0).all()
        for i in range(156):
            others = [j for j in range(3) if j != dc[i]]
            per['margin'].append(lg[i, dc[i]] - lg[i, others].max())
            per['donor_hit'].append(int(am[i] == dc[i]))
            cj = lam[i] * (D[wrong[i]] @ U_src.T)
            per['c0'].append(cj[0])
            per['c1'].append(cj[1])
            per['c2'].append(cj[2])
            per['sem'].append(cos_d(Hr[wrong[i]], Hr[i]))
            if Weff_ent is not None:
                per['tok_ent'].append(cos_d(Weff_ent[ent_tid[ent[wrong[i]]]],
                                            Weff_ent[ent_tid[ent[i]]]))
                per['tok_cls'].append(cos_d(
                    Weff_cls[dcw[dc[i]]], Weff_cls[dcw[int(ks[i])]]))
            per['inj_norm'].append(lam[i] * float(
                np.linalg.norm(D[wrong[i]])))
            per['dom_axis'].append(int(np.abs(cj).argmax()))
            per['valid'].append(int(valid[i]))
            per['step'].append(si)
    for k in per:
        per[k] = np.array(per[k])
    per['ks'] = np.tile(ks, 4)
    per['dc'] = np.tile(dc, 4)

    # ---- anchors (before verdict) ----
    # A2: donor_hit pooled == P4374 report wrong_donor_kd
    v = per['valid'] == 1
    dh_pool = float(per['donor_hit'][v].mean())
    r74 = json.load(open(os.path.join(P74_RES, f'report_{model}.json'),
                         encoding='utf-8'))
    ref = r74['gate']['wrong_donor_kd']
    a2_dev = abs(dh_pool - ref)
    assert a2_dev <= ANCH_DK_TOL, (dh_pool, ref)
    # A3: dom axis from lam-weighted coords == from raw delta coords
    dom_raw = []
    for si in range(1, 5):
        d = D_all[si][wrong] @ U_src.T
        dom_raw.extend(np.abs(d).argmax(axis=1).tolist())
    a3 = float((per['dom_axis'] == np.array(dom_raw)).mean())
    assert a3 == 1.0
    # A1: P4382 det/nondet grouping reproduction (qwen only, via P4380)
    a1 = None
    if model == 'qwen':
        r80 = json.load(open(os.path.join(
            P80_RES, 'report_qwen.json'), encoding='utf-8'))
        pur = {parse_key(k): val
               for k, val in r80['gate']['purity'].items()}
        pure = {k for k, val in pur.items() if val >= 0.9}
        det = np.zeros(156 * 4, dtype=int)
        dstack = []
        for si in range(1, 5):
            d = D_all[si][wrong] @ U_src.T
            dstack.append(d)
        dall = np.concatenate(dstack, 0)
        for i in range(dall.shape[0]):
            j = int(np.abs(dall[i]).argmax())
            sn = '+' if dall[i, j] >= 0 else '-'
            det[i] = 1 if (j, sn) in pure else 0
        dk = (per['donor_hit'] == 1) & v
        n_det = int((v & (det == 1)).sum())
        n_nd = int((v & (det == 0)).sum())
        dk_det = float(dk[v & (det == 1)].mean())
        dk_nd = float(dk[v & (det == 0)].mean())
        r82 = json.load(open(os.path.join(
            P82_RES, 'report_qwen.json'), encoding='utf-8'))
        w82 = r82['gate']['pooled']['wrong']
        a1 = dict(
            n_det=n_det, n_det_ref=w82['n_det'],
            n_nondet=n_nd, n_nondet_ref=w82['n_nondet'],
            dk_det=round(dk_det, 4), dk_det_ref=w82['dk_det'],
            dk_nondet=round(dk_nd, 4), dk_nondet_ref=w82['dk_nondet'])
        assert n_det == w82['n_det'] and n_nd == w82['n_nondet']
        assert abs(dk_det - w82['dk_det']) <= 5e-4
        assert abs(dk_nd - w82['dk_nondet']) <= 5e-4

    # ---- gates ----
    gates = {}
    rng = np.random.default_rng(SEED)
    ci = None
    norm_ok = None
    qtab = None

    def gate_rho(pred):
        x = per[pred][v].astype(np.float64)
        y = per['margin'][v].astype(np.float64)
        ok = ~(np.isnan(x) | np.isnan(y))
        n = int(ok.sum())
        rho = spearman(x[ok], y[ok])
        null = []
        for _ in range(N_PERM):
            xp = x[ok][rng.permutation(n)]
            null.append(spearman(xp, y[ok]))
        null = np.array(null)
        p = float((np.abs(null) >= abs(rho)).mean())
        # norm-quartile consistency
        nj = per['inj_norm'][v][ok]
        qs = np.quantile(nj, [0.25, 0.5, 0.75])
        labs = np.digitize(nj, qs)
        signs, ns = [], []
        for q in range(4):
            m = labs == q
            if m.sum() >= Q_MIN_N:
                signs.append(np.sign(spearman(x[ok][m], y[ok][m])))
                ns.append(int(m.sum()))
            else:
                signs.append(None)
                ns.append(int(m.sum()))
        cons = (sum(1 for s in signs if s is not None
                    and s == np.sign(rho)) >= 3) and len(signs) == 4
        # bootstrap CI
        idxs = np.where(ok)[0]
        bs = []
        for _ in range(N_BOOT):
            sel = rng.choice(idxs, size=len(idxs), replace=True)
            b = spearman(x[sel], y[sel])
            if not np.isnan(b):
                bs.append(b)
        bci = [float(np.quantile(bs, 0.025)),
               float(np.quantile(bs, 0.975))] if len(bs) > 100 else None
        # effect size: top/bottom distance quartile donor_hit
        dqs = np.quantile(x[ok], [0.25, 0.5, 0.75])
        dl = np.digitize(x[ok], dqs)
        lo = float(per['donor_hit'][v][ok][dl == 0].mean()) \
            if (dl == 0).any() else None
        hi = float(per['donor_hit'][v][ok][dl == 3].mean()) \
            if (dl == 3).any() else None
        return dict(pred=pred, rho=round(rho, 4), p=round(p, 4), n=n,
                    norm_quartile_signs=signs, norm_quartile_ns=ns,
                    norm_consistent=bool(cons), boot_ci=bci,
                    dh_lo_q=lo, dh_hi_q=hi,
                    null_abs_q95=round(float(np.quantile(
                        np.abs(null), 0.95)), 4)), \
            cons, [round(float(q), 3) for q in dqs]

    if not exploratory:
        for pred, name in (('sem', 'G-SEM'), ('tok_ent', 'G-TOK')):
            g, cons, _ = gate_rho(pred)
            g['pass'] = bool(abs(g['rho']) >= G_RHO and g['p'] < G_P
                             and cons)
            gates[name] = g
        # G-AX2
        m2 = v & (per['dom_axis'] == 2)
        n2 = int(m2.sum())
        ax2_hit = float(per['donor_hit'][m2].mean()) if n2 else None
        gates['G-AX2'] = dict(n=n2, donor_hit=round(ax2_hit, 4) if n2
                              else None,
                              pass_=bool(n2 >= G_AX2_N
                                         and ax2_hit >= G_AX2))
        # secondary (non-gate)
        m2v = m2
        sec_ax2 = dict(
            rho_sem_axis2=round(spearman(
                per['sem'][m2v], per['margin'][m2v]), 4)
            if ~(np.isnan(per['sem'][m2v])).any() else None,
            rho_sem_absdc2=round(spearman(
                per['sem'][v], np.abs(per['c2'][v])), 4))
        gates['secondary'] = sec_ax2
        graded = gates['G-SEM']['pass'] or gates['G-TOK']['pass']
        if graded:
            verdict = 'OFFAXIS_GRADED'
        elif gates['G-AX2']['pass_']:
            verdict = 'OFFAXIS_ALLORNONE_AX2HOLD'
        else:
            verdict = 'OFFAXIS_UNRESOLVED'
    else:
        verdict = 'EXPLORATORY_NO_GATES'

    # per-step table + margins histograms (structure caliber)
    steps_tab = []
    for si in range(1, 5):
        mv = v & (per['step'] == si)
        steps_tab.append(dict(
            step=si, n=int(mv.sum()),
            donor_hit=round(float(per['donor_hit'][mv].mean()), 4),
            margin_mean=round(float(per['margin'][mv].mean()), 4),
            sem_mean=round(float(np.nanmean(per['sem'][mv])), 4),
            ax2_share=round(float((per['dom_axis'][mv] == 2).mean()), 4)))
    marg = {}
    for (a, b) in sorted({(int(ks[i]), int(dc[i])) for i in range(156)}):
        mm = v & (per['ks'] == a) & (per['dc'] == b)
        marg[f'ks{a}_dc{b}'] = dict(
            n=int(mm.sum()),
            donor_hit=round(float(per['donor_hit'][mm].mean()), 4)
            if mm.any() else None,
            ax2_share=round(float((per['dom_axis'][mm] == 2).mean()), 4)
            if mm.any() else None)

    np.savez_compressed(
        os.path.join(RES, f'raw_{model}.npz'),
        prereg_sha=PREREG_SHA, **{f'per_{k}': per[k] for k in per})
    report = dict(
        prereg_sha=PREREG_SHA, model=model, verdict=verdict,
        exploratory=exploratory,
        gate=dict(gates=gates, constants=dict(
            G_RHO=G_RHO, G_P=G_P, G_AX2=G_AX2, G_AX2_N=G_AX2_N,
            N_PERM=N_PERM, N_BOOT=N_BOOT, SEED=SEED)),
        anchors=dict(
            A2=dict(dh_pool=round(dh_pool, 4), ref=ref,
                    dev=round(a2_dev, 6)),
            A3=dict(dom_axis_match=a3),
            A1=a1),
        steps_table=steps_tab,
        classpair_table=marg)
    json.dump(report, open(os.path.join(
        RES, f'report_{model}.json'), 'w', encoding='utf-8'),
        ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {verdict} '
        + json.dumps({k: gates[k] for k in gates if k != 'secondary'},
                     default=str))
    log('steps: ' + json.dumps(steps_tab))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    ap.add_argument('--model', choices=['qwen', 'gemma'], default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        ks, kd, wrong, z74, U_src, rows, lam_all, D_all, Hr_all, bv = \
            load_core(a.model)
        assert U_src.shape == (3, Hr_all[1].shape[1])
        assert len(rows) == 156
        per = {}
        si = 1
        lg = z74[f'{si}:wrong_c1_logits'].astype(np.float64)
        m = lg[:, 2] - lg[:, :2].max(axis=1)
        assert np.isfinite(m).all()
        d = lam_all[si][:, None] * (D_all[si][wrong] @ U_src.T)
        assert np.isfinite(d).all()
        print('SMOKE PASS', d.shape, float(np.abs(m).mean()))
    else:
        main(a.model, exploratory=(a.model == 'gemma'))
