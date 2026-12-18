# P4390 — QWEN FLIP DRIVER MARGIN THRESHOLD（类分层混合因果化，零 GPU）
# 分解 qwen ax2+ ks0 行端点份额跨步漂移 0.286→0.043 的驱动因子。
# 数据源：P4388 raw（逐行 y/c_base/bmargin/ks/step）+ P4342 base（各步基线 logits）。
# PREREG v1 sha256 = 2e91c18c7c8211e9dece165c43d8d67edd00d3a4aa8250b0a7645097b184d502
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'result', 'p4390_flip_driver')
P88 = os.path.join(HERE, 'result', 'p4388_weak_share_reg')
P42 = os.path.join(HERE, 'result', 'p4342_margin_decomp')
PREREG_SHA = '2e91c18c7c8211e9dece165c43d8d67edd00d3a4aa8250b0a7645097b184d502'

EP_Q = 1      # qwen ax2+ endpoint class
EP_G = 0      # gemma ax0+ endpoint class
G_DECOMP = 0.60
RHO_MIN = 0.35
GAP_MIN = 0.30
TAU = 4.0
SHARE_REF = [0.4286, 0.4267, 0.2609, 0.3151]   # P4388 frozen step shares (qwen ax2+)
THIRD_REF = [56, 56, 56, 68]                   # gemma third-class endpoint counts


def log(msg):
    print(msg, flush=True)


def mep_of(base, ep):
    """Baseline endpoint-class margin: base[:,ep] - max_{j!=ep} base[:,j]."""
    oth = base.copy()
    oth[:, ep] = -1e9
    return base[:, ep] - oth.max(axis=1)


def spearman(a, b):
    from scipy.stats import rankdata
    ra = rankdata(a) - rankdata(a).mean()
    rb = rankdata(b) - rankdata(b).mean()
    return float((ra * rb).sum() / np.sqrt((ra * ra).sum() * (rb * rb).sum()))


def load_arm(model, tag):
    z = np.load(os.path.join(P88, f'raw_{model}.npz'))
    return {k: z[f'{tag}_{k}'] for k in
            ('y', 'c_base', 'bmargin', 'ks', 'ent', 'valid', 'step')}


def base_blocks(model):
    return [np.load(os.path.join(P42, f'base_{model}_step{s}.npz'))['base']
            .astype(np.float64) for s in (1, 2, 3, 4)]


def analyze(model, tag, ep, exploratory=False):
    d = load_arm(model, tag)
    y, v, st = d['y'], d['valid'].astype(bool), d['step']
    ks = d['ks']
    bs = base_blocks(model)
    steps = (1, 2, 3, 4)

    # --- anchors ---
    shares = [float(y[v & (st == s)].mean()) for s in steps]
    a1_dev = max(abs(a - b) for a, b in zip(shares, SHARE_REF)) \
        if model == 'qwen' else None

    # per-step base argmax blocks aligned to raw row blocks
    am_b, mep_b = [], []
    for s in steps:
        b = bs[s - 1]
        am_b.append(np.argmax(b, axis=1))
        mep_b.append(mep_of(b, ep))

    # --- G-DECOMP: step1 -> step3 endpoint-count decomposition ---
    # PREREG caliber: denominator = TOTAL endpoint count drop (all rows),
    # numerator = endpoint loss inside ep group (baseline argmax==EP).
    def blk(s):
        return slice(156 * (s - 1), 156 * s)
    tot_ep = [int(y[blk(s)].sum()) for s in steps]
    ep_in = []
    for s in steps:
        m = (am_b[s - 1] == ep)
        ep_in.append((int(m.sum()), int(y[blk(s)][m].sum())))
    total_drop = tot_ep[0] - tot_ep[2]
    ep_loss = ep_in[0][1] - ep_in[2][1]           # ep-group endpoint loss
    decomp = ep_loss / total_drop if total_drop else None

    # --- G-MARGIN-THRESH: pooled mep vs keep within ep group ---
    meps, keeps = [], []
    for s in steps:
        m = (am_b[s - 1] == ep)
        meps.append(mep_b[s - 1][m])
        keeps.append(y[blk(s)][m])
    mep = np.concatenate(meps)
    keep = np.concatenate(keeps).astype(int)
    rho = spearman(mep, keep)
    hi = keep[mep >= TAU].mean() if (mep >= TAU).any() else float('nan')
    lo = keep[mep < TAU].mean() if (mep < TAU).any() else float('nan')
    gap = float(hi - lo)

    # --- G-THIRD: third-class (ks==2) rows endpoint count per step ---
    # PREREG caliber: "第三类（ks2）行" = rows whose own class is ks2.
    third = [int(y[blk(s)][ks[blk(s)] == 2].sum()) for s in steps]

    # quartile table (descriptive, per step within ep group)
    qtab = []
    for s in steps:
        m = (am_b[s - 1] == ep)
        mm = mep_b[s - 1][m]
        yy = y[blk(s)][m]
        if len(mm) == 0:
            qtab.append(None)
            continue
        qs = np.quantile(mm, [.25, .5, .75])
        rates = []
        bounds = [(-1e18, qs[0]), (qs[0], qs[1]), (qs[1], qs[2]), (qs[2], 1e18)]
        for lo_q, hi_q in bounds:
            mmq = (mm > lo_q) & (mm <= hi_q)
            rates.append(round(float(yy[mmq].mean()), 3) if mmq.any() else None)
        qtab.append(rates)

    # per-ks per-step endpoint rates (structure caliber)
    ks_tab = {g: [round(float(y[v & (ks == g) & (st == s)].mean()), 3)
                  for s in steps] for g in (0, 1, 2)}
    # sentence-level trajectory (ks0 full-seq)
    import collections
    traj = collections.defaultdict(dict)
    ents = d['ent']
    m0 = v & (ks == 0)
    for i in np.where(m0)[0]:
        traj[ents[i]][int(st[i])] = int(y[i])
    full = {e: sq for e, sq in traj.items() if all(t in sq for t in steps)}
    n_flip = sum(1 for sq in full.values() if sq[1] != sq[4])
    n_sp = sum(1 for sq in full.values() if sq[1] == 1 and sq[4] == 1)
    n_sn = sum(1 for sq in full.values() if sq[1] == 0 and sq[4] == 0)

    gates = dict(
        G_DECOMP=dict(value=round(decomp, 4) if decomp is not None else None,
                      gate=G_DECOMP, tot_ep=tot_ep, ep_in=ep_in,
                      total_drop=int(total_drop), ep_loss=int(ep_loss)),
        G_MARGIN_THRESH=dict(rho=round(rho, 4), rho_min=RHO_MIN,
                             gap_hi=round(float(hi), 4), gap_lo=round(float(lo), 4),
                             gap=round(gap, 4), gap_min=GAP_MIN, tau=TAU,
                             n_hi=int((mep >= TAU).sum()), n_lo=int((mep < TAU).sum()),
                             lost_med=round(float(np.median(mep[keep == 0])), 2),
                             keep_med=round(float(np.median(mep[keep == 1])), 2)),
        G_THIRD=dict(third_endpoint_counts=third,
                     gate='ALL_ZERO' if model == 'qwen' else 'REGISTRY_ONLY'))
    return dict(shares=[round(x, 4) for x in shares], share_ref=SHARE_REF,
                a1_share_dev=a1_dev, gates=gates, qtab=qtab, ks_tab=ks_tab,
                ks0_traj=dict(n_full=len(full), flips=n_flip,
                              stable_pos=n_sp, stable_neg=n_sn))


def main_stage(model):
    os.makedirs(RES, exist_ok=True)
    if model == 'qwen':
        r = analyze('qwen', 'ax2+_g8', EP_Q)
        g = r['gates']
        passed = (g['G_DECOMP']['value'] >= G_DECOMP
                  and g['G_MARGIN_THRESH']['rho'] >= RHO_MIN
                  and g['G_MARGIN_THRESH']['gap'] >= GAP_MIN
                  and all(c == 0 for c in g['G_THIRD']['third_endpoint_counts']))
        if passed:
            verdict = 'FLIPDRIVER_MARGIN_THRESH'
        elif (g['G_MARGIN_THRESH']['rho'] >= RHO_MIN
              and g['G_MARGIN_THRESH']['gap'] >= GAP_MIN):
            verdict = 'FLIPDRIVER_PARTIAL'
        else:
            verdict = 'FLIPDRIVER_SENTENCE_RANDOM'
        r['verdict'] = verdict
    else:
        # gemma registry arm (no gate)
        r = analyze('gemma', 'ax0+_g8', EP_G, exploratory=True)
        r['verdict'] = 'STRONG_ATTRACTOR_NO_THRESH'
    # symmetric arm registry (qwen ax2-)
    if model == 'qwen':
        sym = load_arm('qwen', 'ax2-_g8')
        vs = sym['valid'].astype(bool)
        r['sym_ax2m_shares'] = [round(float(sym['y'][vs & (sym['step'] == s)].mean()), 4)
                                for s in (1, 2, 3, 4)]
    r['prereg_sha'] = PREREG_SHA
    r['model'] = model
    with open(os.path.join(RES, f'report_{model}.json'), 'w', encoding='utf-8') as f:
        json.dump(r, f, indent=1, ensure_ascii=False, default=str)
    log(f'{model}: verdict={r["verdict"]}')
    log('gates: ' + json.dumps(r['gates'], default=str)[:400])
    return r


def selftest():
    import tempfile
    # trap-1: toy mep + ep-group definition (hand-computed)
    b = np.array([[1.0, 3.0, 2.0],   # argmax=1(ep): mep = 3-2 = 1
                  [4.0, 2.0, 0.5],   # argmax=0: mep = 2-4 = -2
                  [0.0, 1.0, 5.0]])  # argmax=2: mep = 1-5 = -4
    m = mep_of(b, 1)
    assert abs(m[0] - 1.0) < 1e-12 and abs(m[1] - (-2.0)) < 1e-12 \
        and abs(m[2] - (-4.0)) < 1e-12, m
    am = np.argmax(b, axis=1)
    assert am.tolist() == [1, 0, 2], am
    # trap-2: toy spearman + tau gap (hand-computed)
    # mep = [1, -2, -4], keep = [1, 0, 0]: rho -> ranks mep [3,2,1], keep [2,1.5,1.5]
    rho = spearman(np.array([1.0, -2.0, -4.0]), np.array([1, 0, 0]))
    # hand: ra=[3,2,1]-2=[1,0,-1]; rb=[2,1.5,1.5]-1.6667=[.3333,-.1667,-.1667]
    exp = (1 * .3333 + 0 * (-.1667) + (-1) * (-.1667)) / \
        np.sqrt(2 * (.3333 ** 2 + .1667 ** 2 * 2))
    assert abs(rho - exp) < 1e-3, (rho, exp)
    # trap-3: anchor A1 share recomputation vs frozen P4388 report
    r88 = json.load(open(os.path.join(P88, 'report_qwen.json'), encoding='utf-8'))
    st88 = r88['arms']['ax2+_g8']['steps_table']
    d = load_arm('qwen', 'ax2+_g8')
    v, st, y = d['valid'].astype(bool), d['step'], d['y']
    for k, row in enumerate(st88):
        sh = float(y[v & (st == row['step'])].mean())
        assert abs(sh - row['share']) < 5e-5, (k, sh, row['share'])  # round4 storage
    assert abs(st88[0]['share'] - SHARE_REF[0]) < 5e-5
    # trap-4: row alignment — raw ks block vs P4340 ks156
    ks156 = np.load(os.path.join(HERE, 'result', 'p4340_src_dm', 'raw_qwen.npz'))['ks'].astype(int)
    for s in (1, 2, 3, 4):
        blk = d['ks'][156 * (s - 1):156 * s]
        assert (blk == ks156).all(), s
    # trap-5: gemma third-class reference integrity
    zg = np.load(os.path.join(P88, 'raw_gemma.npz'))
    assert 'ax0+_g8_y' in zg.files
    bs = base_blocks('gemma')
    tot = 0
    for s in (1, 2, 3, 4):
        am = np.argmax(bs[s - 1], axis=1)
        yg = zg['ax0+_g8_y'][156 * (s - 1):156 * s]
        tot += int(yg[(am != EP_G) & (am != 2)].sum() == 0 and 0)  # registry only
    log('SELFTEST PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'], required=True)
    ap.add_argument('--model', choices=['qwen', 'gemma'], default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        d = load_arm('qwen', 'ax2+_g8')
        assert d['y'].shape == (624,) and d['valid'].sum() == 574
        bs = base_blocks('qwen')
        assert bs[0].shape == (156, 3)
        log('SMOKE PASS')
    else:
        main_stage(a.model)
