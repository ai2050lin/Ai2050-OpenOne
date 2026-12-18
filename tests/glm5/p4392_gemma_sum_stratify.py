# P4392 — GEMMA SUM ARM CLASS STRATIFY（零 GPU，复用 P4387 raw）
# 方向独占下逐 ks 分层检验：均匀确定 vs 类分层混合（对照 qwen P4388）。
# PREREG v1 sha256 = 5e665f10440cef94c38619ccd43cfb99333175e5d546d5c89bf3d586d567dbdc
import os, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'result', 'p4392_gemma_sum_stratify')
P87 = os.path.join(HERE, 'result', 'p4387_push_delta')
P74 = os.path.join(HERE, 'result', 'p4374_wrongdonor_ctrl')
P40 = os.path.join(HERE, 'result', 'p4340_src_dm')
PREREG_SHA = '5e665f10440cef94c38619ccd43cfb99333175e5d546d5c89bf3d586d567dbdc'

EP_P, EP_M = 1, 0
STEPS = (1, 2, 3, 4)
RANGE_MAX = 0.05
DIR_MIN = 0.95
DIRWIN_REF, CONWIN_REF, N_AMB_REF = 0.9815, 0.0144, 104


def log(m):
    print(m, flush=True)


def load():
    z = np.load(os.path.join(P87, 'raw_gemma.npz'))
    r40 = np.load(os.path.join(P40, 'raw_gemma.npz'))
    wrong = np.load(os.path.join(P74, 'raw_gemma.npz'))['wrong'].astype(int)
    return z, r40['ks'].astype(int), r40['kd'].astype(int), wrong


def pooled_am(z, pre, g):
    return np.concatenate([z[f'{s}:{pre}_g{g}_am'].astype(int) for s in STEPS])


def main_stage():
    os.makedirs(RES, exist_ok=True)
    z, ks, kd, wrong = load()
    dc = kd[wrong]
    dc4 = np.tile(dc, 4)

    # --- anchors ---
    dhit = [float((z[f'{s}:delta_only_am'].astype(int) == dc).mean()) for s in STEPS]
    # A1: report gate caliber (valid pool & amb excluded)
    # P4387 valid = base argmax == ks
    valid4 = []
    for s in STEPS:
        b = np.load(os.path.join(
            HERE, 'result', 'p4342_margin_decomp',
            f'base_gemma_step{s}.npz'))['base'].astype(np.float64)
        valid4.append(np.argmax(b, axis=1) == ks)
    vp = np.concatenate(valid4)
    amP = pooled_am(z, 'sumP', 8)
    amb = vp & (dc4 == EP_P)
    keep = vp & ~amb
    a1_dir = abs(float((amP[keep] == EP_P).mean()) - DIRWIN_REF)
    a1_con = abs(float((amP[keep] == dc4[keep]).mean()) - CONWIN_REF)
    a1_namb_dev = abs(int(amb.sum()) - N_AMB_REF)
    a1_ok = a1_dir < 5e-4 and a1_con < 5e-3 and a1_namb_dev == 0
    # A2: push purity bit-level
    push_dev = []
    for pre, ep in (('pushP', EP_P), ('pushM', EP_M)):
        am = pooled_am(z, pre, 8)
        push_dev.append(float((am == ep).mean()))
    a2_ok = all(x == 1.0 for x in push_dev)
    a3_ok = np.bincount(dc, minlength=3).tolist() == [52, 26, 78]

    # --- G-UNIFORM: per-ks dirwin spread (full-row caliber) ---
    ks_tab, dc_tab = {}, {}
    for pre, ep in (('sumP', EP_P), ('sumM', EP_M)):
        am = pooled_am(z, pre, 8)
        rates = []
        for g in (0, 1, 2):
            m = np.tile(ks == g, 4)
            rates.append(round(float((am[m] == ep).mean()), 4))
        ks_tab[pre] = rates
        rates_dc = []
        for g in (0, 1, 2):
            m = np.tile(dc == g, 4)
            rates_dc.append(dict(
                n=int(m.sum()),
                dir=round(float((am[m] == ep).mean()), 4),
                con=round(float((am[m] == g).mean()), 4)))
        dc_tab[pre] = rates_dc
    spreads = {pre: round(max(r) - min(r), 4) for pre, r in ks_tab.items()}
    mins = {pre: min(r) for pre, r in ks_tab.items()}
    G_UNIFORM = all(s <= RANGE_MAX for s in spreads.values()) and \
        all(m >= DIR_MIN for m in mins.values())

    # --- G-AGREE: agree rows conwin = 1.0 (g8) ---
    agree = {}
    for pre, ep in (('sumP', EP_P), ('sumM', EP_M)):
        am = pooled_am(z, pre, 8)
        m = np.tile(dc == ep, 4)
        agree[pre] = dict(
            n=int(m.sum()),
            conwin=round(float((am[m] == ep).mean()), 6))
    G_AGREE = all(v['conwin'] == 1.0 for v in agree.values())

    # --- registry: g4 escape structure ---
    reg4 = {}
    for pre, ep in (('sumP', EP_P), ('sumM', EP_M)):
        am = pooled_am(z, pre, 4)
        rows = []
        for g in (0, 1, 2):
            m = np.tile(dc == g, 4)
            rows.append(dict(
                n=int(m.sum()),
                dir=round(float((am[m] == ep).mean()), 4),
                con=round(float((am[m] == g).mean()), 4)))
        reg4[pre] = rows

    verdict = ('DIRDOM_UNIFORM_NO_STRATIFY' if (G_UNIFORM and G_AGREE)
               else ('DIRDOM_STRATIFIED' if not G_UNIFORM else 'DIRDOM_PARTIAL'))
    r = dict(
        prereg_sha=PREREG_SHA, verdict=verdict,
        anchors=dict(
            A1=dict(dir_dev=round(float(a1_dir), 6), con_dev=round(float(a1_con), 6),
                    namb_dev=int(a1_namb_dev), ok=bool(a1_ok)),
            A2=dict(push_purity=[round(x, 6) for x in push_dev], ok=bool(a2_ok)),
            A3=dict(dc_bincount=np.bincount(dc, minlength=3).tolist(), ok=bool(a3_ok)),
            delta_dhit=[round(x, 4) for x in dhit]),
        gates=dict(
            G_UNIFORM=dict(passed=bool(G_UNIFORM), ks_tab=ks_tab,
                           spreads=spreads, mins=mins,
                           range_max=RANGE_MAX, dir_min=DIR_MIN),
            G_AGREE=dict(passed=bool(G_AGREE), agree=agree)),
        registry=dict(g4_dc_table=reg4, g8_dc_table=dc_tab))
    with open(os.path.join(RES, 'report_gemma.json'), 'w', encoding='utf-8') as f:
        json.dump(r, f, indent=1, ensure_ascii=False, default=str)
    log(f'verdict={verdict}')
    log('ks_tab: ' + json.dumps(ks_tab) + '  spreads: ' + json.dumps(spreads))
    log('agree: ' + json.dumps(agree))


def selftest():
    z, ks, kd, wrong = load()
    dc = kd[wrong]
    # trap-1: dc construction + composition (hand-frozen)
    assert (np.bincount(dc, minlength=3) == [52, 26, 78]).all()
    # trap-2: push arms bit-pure (frozen refs P4387 A1)
    for pre, ep in (('pushP', EP_P), ('pushM', EP_M)):
        am = pooled_am(z, pre, 8)
        assert (am == ep).all(), pre
    # trap-3: sumM g8 all-rows dirwin = 1.0 (hand-verified in exploration)
    am = pooled_am(z, 'sumM', 8)
    assert float((am == EP_M).mean()) == 1.0
    # trap-4: toy spread gate (hand-computed)
    rates = [0.981, 0.981, 0.995]
    assert max(rates) - min(rates) <= RANGE_MAX and min(rates) >= DIR_MIN
    rates2 = [0.90, 0.99, 0.95]
    assert (max(rates2) - min(rates2)) > RANGE_MAX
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
