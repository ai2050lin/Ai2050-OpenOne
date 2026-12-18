# P4391 — QWEN SUM SIGN CHANNEL LOCATE（零 GPU，复用 P4387 raw）
# sumP/sumM 反差通道定位：符号不对称 vs dc 构成效应（Oaxaca 分解）。
# PREREG v1 sha256 = 7ce6ded7044501a2ecf0a9389be12563f060edab5c047264ab35989e3e3df2d5
import os, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'result', 'p4391_sum_sign_channel')
P87 = os.path.join(HERE, 'result', 'p4387_push_delta')
P74 = os.path.join(HERE, 'result', 'p4374_wrongdonor_ctrl')
P40 = os.path.join(HERE, 'result', 'p4340_src_dm')
P42 = os.path.join(HERE, 'result', 'p4342_margin_decomp')
PREREG_SHA = '7ce6ded7044501a2ecf0a9389be12563f060edab5c047264ab35989e3e3df2d5'

EP_P, EP_M = 2, 1
STEPS = (1, 2, 3, 4)
DHIT_REF = [0.827, 0.814, 0.853, 0.994]
DIRWIN_REF = {'sumP_g8': 0.6063, 'sumM_g8': 0.5428}
RATIO_MAX = 0.25
BINARY_MIN = 0.95


def log(m):
    print(m, flush=True)


def load():
    z = np.load(os.path.join(P87, 'raw_qwen.npz'))
    r40 = np.load(os.path.join(P40, 'raw_qwen.npz'))
    wrong = np.load(os.path.join(P74, 'raw_qwen.npz'))['wrong'].astype(int)
    ks = r40['ks'].astype(int)
    kd = r40['kd'].astype(int)
    return z, ks, kd, wrong


def main_stage():
    os.makedirs(RES, exist_ok=True)
    z, ks, kd, wrong = load()
    dc = kd[wrong]

    # --- anchors ---
    dhit = [float((z[f'{s}:delta_only_am'].astype(int) == dc).mean()) for s in STEPS]
    a2_dev = max(abs(a - b) for a, b in zip(dhit, DHIT_REF))
    dc_uniq = [np.bincount(dc, minlength=3).tolist()] * 1
    a3_ok = np.bincount(dc, minlength=3).tolist() == [52, 26, 78]
    # A1: recompute report dirwin caliber = conflict rows, valid pool
    # valid caliber (P4387): base argmax == ks
    valid = {}
    for s in STEPS:
        b = np.load(os.path.join(P42, f'base_qwen_step{s}.npz'))['base'].astype(np.float64)
        valid[s] = np.argmax(b, axis=1) == ks
    a1_dev = {}
    for tag, ref in DIRWIN_REF.items():
        pre = 'sumP' if 'sumP' in tag else 'sumM'
        ep = EP_P if pre == 'sumP' else EP_M
        am = np.concatenate([z[f'{s}:{pre}_g8_am'].astype(int) for s in STEPS])
        dc4 = np.tile(dc, 4)
        vp = np.concatenate([valid[s] for s in STEPS])
        conf = vp & (dc4 != ep)
        a1_dev[tag] = abs(float((am[conf] == ep).mean()) - ref)
    push_dev = []
    for pre, ep in (('pushP', EP_P), ('pushM', EP_M)):
        am = np.concatenate([z[f'{s}:{pre}_g8_am'].astype(int) for s in STEPS])
        push_dev.append(float((am == ep).mean()))
    a1_ok = all(v < 5e-4 for v in a1_dev.values()) and \
        all(abs(x - 1.0) < 5e-4 for x in push_dev)

    # --- gates ---
    agree_tab, conf_tab = [], []
    for pre, ep in (('sumP', EP_P), ('sumM', EP_M)):
        ag, cf = [], []
        for s in STEPS:
            am = z[f'{s}:{pre}_g8_am'].astype(int)
            ag.append(float((am[dc == ep] == ep).mean()))
            cm = dc != ep
            d = float((am[cm] == ep).mean())
            c = float((am[cm] == dc[cm]).mean())
            cf.append((round(d, 4), round(c, 4), round(d + c, 4)))
        agree_tab.append((pre, ag))
        conf_tab.append((pre, cf))
    G_AGREE = all(x == 1.0 for _, row in agree_tab for x in row)
    G_BINARY = all(row[2] >= BINARY_MIN for _, row in conf_tab for row in row)

    # --- Oaxaca decomposition (g8 pooled, conflict rows) ---
    dc0 = dc == 0
    sp = np.concatenate([z[f'{s}:sumP_g8_am'].astype(int) for s in STEPS])
    sm = np.concatenate([z[f'{s}:sumM_g8_am'].astype(int) for s in STEPS])
    dc4 = np.tile(dc, 4)
    dc04 = np.tile(dc0, 4)
    confP = dc4 != EP_P
    confM = dc4 != EP_M
    r0P = float((sp[dc04] == EP_P).mean())
    r0M = float((sm[dc04] == EP_M).mean())
    r1P = float((sp[confP & (dc4 == 1)] == EP_P).mean())
    r2M = float((sm[confM & (dc4 == 2)] == EP_M).mean())
    n0P = int((confP & dc04).sum())
    n1P = int((confP & (dc4 == 1)).sum())
    n0M = int((confM & dc04).sum())
    n2M = int((confM & (dc4 == 2)).sum())
    poolP = float((sp[confP] == EP_P).mean())
    poolM = float((sm[confM] == EP_M).mean())
    delta = poolP - poolM
    comp_dc0 = (n0P / (n0P + n1P) - n0M / (n0M + n2M)) * (r0P + r0M) / 2
    nonshared = n1P / (n0P + n1P) * r1P - n2M / (n0M + n2M) * r2M
    rate_asym = n0M / (n0M + n2M) * (r0P - r0M)
    recon = comp_dc0 + nonshared + rate_asym
    asym_share = abs(rate_asym / delta) if abs(delta) > 1e-12 else float('nan')
    G_COMP = asym_share <= RATIO_MAX

    # --- registries (no gate) ---
    reg_g4 = {}
    for g in (4,):
        row = {}
        for pre, ep in (('sumP', EP_P), ('sumM', EP_M)):
            am = np.concatenate([z[f'{s}:{pre}_g{g}_am'].astype(int) for s in STEPS])
            cm4 = dc4 != ep
            row[pre] = dict(
                dir=round(float((am[cm4] == ep).mean()), 4),
                con=round(float((am[cm4] == dc4[cm4]).mean()), 4))
        reg_g4[f'g{g}'] = row
    # readout linearity
    lin = []
    for pre, ppref in (('sumP_g8', 'pushP_g8'), ('sumM_g8', 'pushM_g8')):
        for s in STEPS:
            Ls = z[f'{s}:{pre}_logits'].astype(np.float64)
            Lp = z[f'{s}:{ppref}_logits'].astype(np.float64)
            Ld = z[f'{s}:delta_only_logits'].astype(np.float64)
            base = np.load(os.path.join(
                P42, f'base_qwen_step{s}.npz'))['base'].astype(np.float64)
            pred = Lp + Ld - base
            lin.append(dict(arm=pre, step=s,
                            corr=round(float(np.corrcoef(
                                np.stack([Ls.ravel(), pred.ravel()]))[0, 1]), 4),
                            argmax_agree=round(float(
                                (np.argmax(Ls, 1) == np.argmax(pred, 1)).mean()), 4)))

    verdict = ('CONTEST_COMPOSITION_DOMINANT' if (G_AGREE and G_BINARY and G_COMP)
               else ('CONTEST_SIGN_ASYMMETRIC' if (G_AGREE and G_BINARY)
                     else 'CONTEST_PARTIAL'))
    r = dict(
        prereg_sha=PREREG_SHA, verdict=verdict,
        anchors=dict(
            A1_dirwin_dev={k: round(v, 6) for k, v in a1_dev.items()},
            A1_push_dev=[round(x, 6) for x in push_dev],
            A1_ok=bool(a1_ok),
            A2_dhit=[round(x, 4) for x in dhit], A2_dev=round(a2_dev, 6),
            A3_dc_bincount=dc_uniq[0], A3_ok=bool(a3_ok)),
        gates=dict(
            G_AGREE=dict(passed=bool(G_AGREE), table=[(p, row) for p, row in agree_tab]),
            G_CONFLICT_BINARY=dict(passed=bool(G_BINARY), table=conf_tab,
                                   min_required=BINARY_MIN),
            G_COMP_DECOMP=dict(passed=bool(G_COMP), ratio_max=RATIO_MAX,
                               delta=round(float(delta), 4),
                               comp_dc0=round(float(comp_dc0), 4),
                               nonshared=round(float(nonshared), 4),
                               rate_asym=round(float(rate_asym), 4),
                               recon=round(float(recon), 4),
                               asym_share=round(float(asym_share), 4),
                               pool=[round(poolP, 4), round(poolM, 4)],
                               per_dc=dict(r0P=round(r0P, 4), r0M=round(r0M, 4),
                                           r1P=round(r1P, 4), r2M=round(r2M, 4),
                                           n0P=n0P, n1P=n1P, n0M=n0M, n2M=n2M))),
        registry=dict(g4_conflict=reg_g4, linearity=lin))
    with open(os.path.join(RES, 'report_qwen.json'), 'w', encoding='utf-8') as f:
        json.dump(r, f, indent=1, ensure_ascii=False, default=str)
    log(f'verdict={verdict}  asym_share={asym_share:.3f}')


def selftest():
    z, ks, kd, wrong = load()
    dc = kd[wrong]
    # trap-1: dc definition (hand-check wrong pairing from P4374)
    assert dc.shape == (156,) and set(np.unique(dc)) <= {0, 1, 2}
    assert (np.bincount(dc, minlength=3) == [52, 26, 78]).all()
    # trap-2: push arms pure (frozen refs)
    for pre, ep in (('pushP', EP_P), ('pushM', EP_M)):
        for s in STEPS:
            am = z[f'{s}:{pre}_g8_am'].astype(int)
            assert (am == ep).all(), (pre, s)
    # trap-3: agree rows dirwin must be 1.0 by construction check on step1
    for pre, ep in (('sumP', EP_P), ('sumM', EP_M)):
        am = z[f'1:{pre}_g8_am'].astype(int)
        assert float((am[dc == ep] == ep).mean()) == 1.0
    # trap-4: toy oaxaca (hand-computed)
    # w0P=0.5, w1P=0.5, w0M=0.5, w2M=0.5; r0P=0.8, r0M=0.6, r1P=0.4, r2M=0.2
    n0P = n1P = n0M = n2M = 50
    r0P, r0M, r1P, r2M = 0.8, 0.6, 0.4, 0.2
    comp = (0.5 - 0.5) * ((r0P + r0M) / 2)
    nonsh = 0.5 * r1P - 0.5 * r2M
    rate = 0.5 * (r0P - r0M)
    delta = (0.5 * r0P + 0.5 * r1P) - (0.5 * r0M + 0.5 * r2M)
    assert abs((comp + nonsh + rate) - delta) < 1e-12
    # delta = 0.6-0.4 = 0.2; comp=0, nonsh=0.1, rate=0.1
    assert abs(delta - 0.2) < 1e-12 and abs(rate - 0.1) < 1e-12
    log('SELFTEST PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'], required=True)
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        z, ks, kd, wrong = load()
        assert z['1:sumP_g8_am'].shape == (156,)
        assert z['1:sumP_g8_logits'].shape == (156, 3)
        log('SMOKE PASS')
    else:
        main_stage()
